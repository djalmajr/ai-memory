//! Which requests a page of another origin sent, from what its browser says of
//! them. One rule for the machine and admin routes of a server without auth and
//! for the admin writes of `/api/v1`.

use axum::extract::Request;
use axum::http::{StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

/// Whether a browser marks this request as issued by a page of another origin.
///
/// `Sec-Fetch-Site` is computed by the browser and decides when present. A
/// browser too old to send it still sends `Origin` on every cross-origin
/// `POST`, so that falls back to comparing `Origin` with `Host`; `Origin: null`
/// (sandboxed frames, some redirects) never matches.
#[must_use]
pub fn is_cross_origin_browser_request(headers: &axum::http::HeaderMap) -> bool {
    if let Some(site) = headers.get("sec-fetch-site") {
        return !matches!(site.to_str(), Ok("same-origin" | "none"));
    }
    let Some(origin) = headers.get(header::ORIGIN) else {
        return false;
    };
    let host = headers.get(header::HOST).and_then(|h| h.to_str().ok());
    let authority = origin
        .to_str()
        .ok()
        .and_then(|origin| origin.split_once("://"))
        .map(|(_, authority)| authority);
    match (authority, host) {
        (Some(authority), Some(host)) => !authority.eq_ignore_ascii_case(host),
        _ => true,
    }
}

/// Whether a browser says this request was not issued by script `fetch()` or
/// XHR (`Sec-Fetch-Dest` other than `empty`). A value that is not valid UTF-8
/// is refused; an absent header leaves the decision to the origin check.
#[must_use]
pub fn is_non_script_browser_request(headers: &axum::http::HeaderMap) -> bool {
    headers
        .get("sec-fetch-dest")
        .is_some_and(|dest| !dest.to_str().is_ok_and(|d| d.eq_ignore_ascii_case("empty")))
}

/// The answer to a refused one.
#[must_use]
pub fn refusal() -> Response {
    (StatusCode::FORBIDDEN, "browser request refused\n").into_response()
}

/// Refuse a request from another origin, with or without auth and also from one
/// that `--cors-allow-origin` lets read the API. For the admin writes that are
/// under `/api/v1`, whose CORS policy `/admin` does not have.
pub(crate) async fn same_origin_only(request: Request, next: Next) -> Response {
    let headers = request.headers();
    if is_cross_origin_browser_request(headers) || is_non_script_browser_request(headers) {
        tracing::debug!(
            path = request.uri().path(),
            "rejected an admin write from another origin"
        );
        return refusal();
    }
    next.run(request).await
}
