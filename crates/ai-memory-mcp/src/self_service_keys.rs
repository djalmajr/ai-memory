//! Personal native API keys through existing browser-session authentication.
use crate::{auth::AuthState, human_auth::require_session};
use ai_memory_core::{ApiCredentialId, UserId};
use ai_memory_store::{ReaderPool, StoreError, TokenPepper, WriterHandle};
use axum::{
    Extension, Json, Router,
    extract::{Path, State},
    http::{Request, StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, patch, post},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::sync::Arc;

/// Longest label a user may give a self-issued key, in characters.
pub const MAX_LABEL_CHARS: usize = 128;
/// Active (unrevoked, unexpired) self-issued keys one user may hold at once.
pub const MAX_ACTIVE_KEYS_PER_USER: usize = 20;

/// Dependencies resolved once at startup; credentials never read server config.
#[derive(Clone)]
pub struct SelfServiceKeysState {
    /// Read pool for credential ownership.
    pub reader: ReaderPool,
    /// Existing single writer.
    pub writer: WriterHandle,
    /// Server-configured native-key pepper.
    pub pepper: Option<TokenPepper>,
}
/// Human sessions only. Machine bearers and pending password changes are refused.
pub fn router(state: SelfServiceKeysState, auth: Arc<AuthState>) -> Router {
    Router::new()
        .route(
            "/management/v1/credentials",
            get(credentials).post(create_credential),
        )
        .route("/management/v1/credentials/{id}", patch(update_credential))
        .route(
            "/management/v1/credentials/{id}/revoke",
            post(revoke_credential),
        )
        .with_state(Arc::new(state))
        .layer(middleware::from_fn(ready))
        .layer(middleware::from_fn_with_state(auth, require_session))
        .layer(middleware::from_fn(no_store))
}
async fn no_store(req: Request<axum::body::Body>, next: Next) -> Response {
    let mut response = next.run(req).await;
    response.headers_mut().insert(
        header::CACHE_CONTROL,
        axum::http::HeaderValue::from_static("private, no-store"),
    );
    response
}

async fn ready(
    Extension(live): Extension<ai_memory_store::LiveWebSession>,
    req: Request<axum::body::Body>,
    next: Next,
) -> Response {
    if live.user.must_change_password {
        return error(StatusCode::FORBIDDEN, "password change required");
    }
    next.run(req).await
}

fn error(status: StatusCode, message: &str) -> Response {
    (status, Json(json!({"error": message}))).into_response()
}

fn store_error(e: StoreError) -> Response {
    match e {
        StoreError::NotFound(_) => error(StatusCode::NOT_FOUND, "not found"),
        StoreError::Forbidden(message) => error(StatusCode::FORBIDDEN, message),
        StoreError::InvalidState(message) => error(StatusCode::CONFLICT, &message),
        other => {
            tracing::warn!(error = %other, "management store operation failed");
            error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "management operation failed",
            )
        }
    }
}

async fn credentials(
    State(state): State<Arc<SelfServiceKeysState>>,
    Extension(user): Extension<UserId>,
) -> Result<Json<Value>, Response> {
    Ok(Json(
        json!({"credentials": state.reader.list_api_credentials_for_user(user).await.map_err(store_error)?}),
    ))
}

#[derive(Deserialize)]
struct KeyBody {
    label: String,
}

pub(crate) fn validate_label(label: &str) -> Result<&str, String> {
    let label = label.trim();
    if label.is_empty() || label.chars().count() > MAX_LABEL_CHARS {
        Err(format!(
            "label must be 1 to {MAX_LABEL_CHARS} characters after trimming"
        ))
    } else {
        Ok(label)
    }
}

async fn create_credential(
    State(state): State<Arc<SelfServiceKeysState>>,
    Extension(user): Extension<UserId>,
    Json(body): Json<KeyBody>,
) -> Result<Json<Value>, Response> {
    let label =
        validate_label(&body.label).map_err(|message| error(StatusCode::BAD_REQUEST, &message))?;
    let pepper = state
        .pepper
        .as_ref()
        .ok_or_else(|| error(StatusCode::CONFLICT, "API keys are not configured"))?;
    let token = ai_memory_store::generate_api_key().map_err(store_error)?;
    let id = state
        .writer
        .create_api_credential_within_limit(
            ApiCredentialId::new(),
            user,
            label.to_owned(),
            ai_memory_store::hash_token(&token, pepper),
            Some(ai_memory_store::api_key_preview(&token)),
            MAX_ACTIVE_KEYS_PER_USER,
        )
        .await
        .map_err(store_error)?;
    Ok(Json(json!({"id": id, "token": token})))
}

async fn update_credential(
    State(state): State<Arc<SelfServiceKeysState>>,
    Extension(user): Extension<UserId>,
    Path(id): Path<ApiCredentialId>,
    Json(body): Json<KeyBody>,
) -> Result<Json<Value>, Response> {
    let label =
        validate_label(&body.label).map_err(|message| error(StatusCode::BAD_REQUEST, &message))?;
    let key = state
        .reader
        .find_api_credential(id)
        .await
        .map_err(store_error)?
        .filter(|key| key.user_id == user && key.revoked_at.is_none())
        .ok_or_else(|| error(StatusCode::NOT_FOUND, "credential not found"))?;
    let updated = state
        .writer
        .update_api_credential_label(key.id, label.to_owned())
        .await
        .map_err(store_error)?;
    if !updated {
        return Err(error(StatusCode::NOT_FOUND, "credential not found"));
    }
    Ok(Json(json!({"id": key.id, "label": label})))
}

async fn revoke_credential(
    State(state): State<Arc<SelfServiceKeysState>>,
    Extension(user): Extension<UserId>,
    Path(id): Path<ApiCredentialId>,
) -> Result<Json<Value>, Response> {
    let key = state
        .reader
        .find_api_credential(id)
        .await
        .map_err(store_error)?
        // A foreign id and an already-revoked one both read as absent, so
        // the response never confirms another user's credential exists.
        .filter(|key| key.user_id == user && key.revoked_at.is_none())
        .ok_or_else(|| error(StatusCode::NOT_FOUND, "credential not found"))?;
    state
        .writer
        .revoke_api_credential(key.id)
        .await
        .map_err(store_error)?;
    Ok(Json(json!({"revoked": true})))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::human_auth::{HumanAuthRuntime, LoginLimiter};
    use ai_memory_core::{NewUser, UserRole};
    use ai_memory_store::{Store, hash_session_secret};
    use axum::body::Body;
    use axum::http::Request;
    use tempfile::TempDir;
    use tower::ServiceExt;

    const KEYS: &str = "/management/v1/credentials";

    struct Browser {
        cookie: String,
        csrf: String,
        user: UserId,
    }

    struct Harness {
        _tmp: TempDir,
        store: Store,
        router: Router,
        alice: Browser,
        bob: Browser,
    }

    async fn browser(store: &Store, name: &str) -> Browser {
        let phc = ai_memory_store::password::hash_password("password-for-test".into())
            .await
            .unwrap();
        let user = store
            .writer
            .create_human_user(
                NewUser {
                    username: name.into(),
                    name: None,
                    email: None,
                },
                UserRole::User,
                Some(phc.clone()),
                false,
            )
            .await
            .unwrap();
        let secret = ai_memory_store::web_sessions::generate_session_secret().unwrap();
        let csrf = ai_memory_store::web_sessions::generate_csrf_secret().unwrap();
        store
            .writer
            .issue_web_session(
                user,
                phc,
                UserRole::User,
                false,
                hash_session_secret(&secret),
                hash_session_secret(&csrf),
            )
            .await
            .unwrap();
        Browser {
            cookie: format!("ai_memory_session={secret}; ai_memory_csrf={csrf}"),
            csrf,
            user,
        }
    }

    async fn harness() -> Harness {
        let tmp = TempDir::new().unwrap();
        let store = Store::open(tmp.path()).unwrap();
        let alice = browser(&store, "alice").await;
        let bob = browser(&store, "bob").await;
        let auth = Arc::new(AuthState::new(Some("root-bearer".into())).with_human(
            HumanAuthRuntime {
                reader: store.reader.clone(),
                writer: store.writer.clone(),
                recovery_token_hash: None,
                root_username: "root".into(),
                root_name: None,
                root_email: None,
                reserved_passwords: vec![],
                trusted_proxy_cidrs: vec![],
                limiter: Arc::new(LoginLimiter::default()),
            },
        ));
        let router = router(
            SelfServiceKeysState {
                reader: store.reader.clone(),
                writer: store.writer.clone(),
                pepper: Some(TokenPepper::new("test-pepper")),
            },
            auth,
        );
        Harness {
            _tmp: tmp,
            store,
            router,
            alice,
            bob,
        }
    }

    async fn call(
        h: &Harness,
        browser: Option<&Browser>,
        method: &str,
        uri: &str,
        body: Value,
        csrf: bool,
    ) -> (StatusCode, Value) {
        let mut request = Request::builder()
            .method(method)
            .uri(uri)
            .header("content-type", "application/json");
        if let Some(browser) = browser {
            request = request.header("cookie", &browser.cookie);
            if csrf {
                request = request.header("x-csrf-token", &browser.csrf);
            }
        }
        let response = h
            .router
            .clone()
            .oneshot(request.body(Body::from(body.to_string())).unwrap())
            .await
            .unwrap();
        assert_eq!(response.headers()["cache-control"], "private, no-store");
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), 1_000_000)
            .await
            .unwrap();
        (
            status,
            serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        )
    }

    async fn issue(h: &Harness, who: &Browser, label: &str) -> (StatusCode, Value) {
        call(h, Some(who), "POST", KEYS, json!({"label": label}), true).await
    }

    async fn update(
        h: &Harness,
        who: &Browser,
        id: &str,
        label: &str,
        csrf: bool,
    ) -> (StatusCode, Value) {
        call(
            h,
            Some(who),
            "PATCH",
            &format!("{KEYS}/{id}"),
            json!({"label": label}),
            csrf,
        )
        .await
    }

    async fn credential(h: &Harness, id: &str) -> ai_memory_core::ApiCredential {
        h.store
            .reader
            .find_api_credential(id.parse().unwrap())
            .await
            .unwrap()
            .unwrap()
    }

    #[tokio::test]
    async fn self_service_keys_update_credential_changes_own_label_without_rotating_token() {
        let h = harness().await;
        let issued = issue(&h, &h.alice, "before").await;
        assert_eq!(issued.0, StatusCode::OK);
        let id = issued.1["id"].as_str().unwrap().to_string();
        let token = issued.1["token"].as_str().unwrap().to_string();
        let before = credential(&h, &id).await;

        let (status, body) = update(&h, &h.alice, &id, "  after  ", true).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, json!({"id": id.clone(), "label": "after"}));
        let after = credential(&h, &id).await;
        let mut expected = before.clone();
        expected.label = "after".into();
        assert_eq!(after, expected);
        let listed = h
            .store
            .reader
            .list_api_credentials_for_user(h.alice.user)
            .await
            .unwrap();
        assert_eq!(listed[0].label, "after");
        let hash = ai_memory_store::hash_token(&token, &TokenPepper::new("test-pepper"));
        assert!(
            h.store
                .reader
                .find_active_user_by_token_hash(hash)
                .await
                .unwrap()
                .is_some()
        );
    }

    #[tokio::test]
    async fn self_service_keys_update_credential_refuses_foreign_revoked_unknown_csrf_and_machine()
    {
        let h = harness().await;
        let alice = issue(&h, &h.alice, "alice").await.1;
        let bob = issue(&h, &h.bob, "bob").await.1;
        let alice_id = alice["id"].as_str().unwrap();
        let bob_id = bob["id"].as_str().unwrap();
        let alice_token = alice["token"].as_str().unwrap();

        let (status, body) = update(&h, &h.alice, bob_id, "stolen", true).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(body, json!({"error": "credential not found"}));
        assert_eq!(credential(&h, bob_id).await.label, "bob");

        let unknown = ApiCredentialId::new().to_string();
        let (status, body) = update(&h, &h.alice, &unknown, "unknown", true).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(body, json!({"error": "credential not found"}));

        assert_eq!(
            update(&h, &h.alice, alice_id, "no-csrf", false).await.0,
            StatusCode::FORBIDDEN
        );
        assert_eq!(credential(&h, alice_id).await.label, "alice");

        let response = h
            .router
            .clone()
            .oneshot(
                Request::builder()
                    .method("PATCH")
                    .uri(format!("{KEYS}/{alice_id}"))
                    .header("content-type", "application/json")
                    .header("authorization", format!("Bearer {alice_token}"))
                    .body(Body::from(json!({"label": "machine"}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(credential(&h, alice_id).await.label, "alice");

        let revoke = format!("{KEYS}/{alice_id}/revoke");
        assert_eq!(
            call(&h, Some(&h.alice), "POST", &revoke, json!({}), true)
                .await
                .0,
            StatusCode::OK
        );
        let (status, body) = update(&h, &h.alice, alice_id, "revoked", true).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(body, json!({"error": "credential not found"}));
        assert_eq!(credential(&h, alice_id).await.label, "alice");
    }

    #[tokio::test]
    async fn self_service_keys_update_credential_validates_trimmed_labels() {
        let h = harness().await;
        let issued = issue(&h, &h.alice, "before").await;
        let id = issued.1["id"].as_str().unwrap().to_string();
        for label in [
            String::new(),
            "  \t ".into(),
            "x".repeat(129),
            "é".repeat(129),
        ] {
            let (status, body) = update(&h, &h.alice, &id, &label, true).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "label {label:?}");
            assert_eq!(
                body["error"].as_str().unwrap(),
                "label must be 1 to 128 characters after trimming"
            );
            assert_eq!(credential(&h, &id).await.label, "before");
        }
        let (status, body) = update(&h, &h.alice, &id, &"é".repeat(128), true).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["label"].as_str().unwrap().chars().count(), 128);
        assert_eq!(credential(&h, &id).await.label, "é".repeat(128));
    }
}
