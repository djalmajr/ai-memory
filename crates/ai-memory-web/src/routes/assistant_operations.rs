//! The operations the assistant may propose, as data.
//!
//! One [`Operation`] of [`CATALOG`] is everything the engine and the interface
//! know about an operation: what the model is told, which arguments it takes,
//! who may run it, the route that runs it and how its request is built. The
//! prompt lines, the check of a call, the body of the proposal and the answer
//! of `GET /api/v1/assistant/operations` all come from it, so adding an
//! operation is adding an entry.
//!
//! Nothing here runs an operation. The interface calls the route after the
//! person confirms, and the route checks the permission again.

use std::collections::BTreeMap;
use std::sync::Arc;

use ai_memory_core::{AuthLevel, Capability};
use axum::Json;
use axum::extract::{Extension, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};

use crate::state::WebState;

/// What decides which of two projects of one name stays.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Weight {
    /// It is tied to a repository.
    pub(crate) has_identity: bool,
    /// Its unexpired latest pages.
    pub(crate) pages: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Side {
    One,
    Other,
}

/// Why one of two projects of one name stays.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Because {
    Repository,
    MorePages,
}

/// The one rule for the direction of a merge of two projects of one name, for
/// the notice and for the refusal of the name: the one tied to a repository
/// stays, or else the one with more pages. Two repositories are not one project,
/// and two that nothing tells apart are for the person to choose.
pub(crate) fn which_stays(one: Weight, other: Weight) -> Option<(Side, Because)> {
    let side = |one_stays| if one_stays { Side::One } else { Side::Other };
    match (one.has_identity, other.has_identity) {
        (true, true) => None,
        (false, false) if one.pages == other.pages => None,
        (false, false) => Some((side(one.pages > other.pages), Because::MorePages)),
        (one_has, _) => Some((side(one_has), Because::Repository)),
    }
}

/// The part of the server an operation belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Group {
    Project,
    #[expect(dead_code, reason = "a group of the contract with no operation yet")]
    Session,
    #[expect(dead_code, reason = "a group of the contract with no operation yet")]
    People,
    Maintenance,
    Proposal,
}

impl Group {
    const fn name(self) -> &'static str {
        match self {
            Self::Project => "project",
            Self::Session => "session",
            Self::People => "people",
            Self::Maintenance => "maintenance",
            Self::Proposal => "proposal",
        }
    }
}

/// What an argument holds, and so how a call is checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Text,
    Flag,
    /// The id of a pending write.
    PendingId,
    /// The workspace of the operation; the open project's when left out.
    Workspace,
    /// The name of the operation's project; the open one when left out.
    ProjectName,
    /// A project by name or by id, sent to the route by id. A
    /// name may turn out ambiguous, and the refusal then lists the ids.
    Project,
    /// The name a project or a workspace will have.
    NewName,
}

impl Kind {
    const fn name(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Flag => "boolean",
            Self::PendingId => "pending_id",
            Self::Workspace => "workspace",
            Self::ProjectName => "project_name",
            Self::Project => "project",
            Self::NewName => "new_name",
        }
    }
}

#[derive(Debug)]
pub(crate) struct Argument {
    pub(crate) name: &'static str,
    pub(crate) kind: Kind,
    pub(crate) required: bool,
    /// Most characters it may have.
    pub(crate) max_chars: Option<usize>,
}

impl Argument {
    const fn required(name: &'static str, kind: Kind, max_chars: Option<usize>) -> Self {
        Self {
            name,
            kind,
            required: true,
            max_chars,
        }
    }

    const fn optional(name: &'static str, kind: Kind, max_chars: Option<usize>) -> Self {
        Self {
            name,
            kind,
            required: false,
            max_chars,
        }
    }
}

/// How much of the server one run of the operation touches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Reach {
    Server,
    Project,
    TwoProjects,
}

impl Reach {
    const fn name(self) -> &'static str {
        match self {
            Self::Server => "server",
            Self::Project => "project",
            Self::TwoProjects => "two_projects",
        }
    }
}

/// Where the route reads a field of the proposal's `body`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Place {
    Body,
    Query,
    /// The `{name}` of the route's path.
    Path,
}

impl Place {
    const fn name(self) -> &'static str {
        match self {
            Self::Body => "body",
            Self::Query => "query",
            Self::Path => "path",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Source {
    /// The checked value of this argument: the canonical name of a workspace
    /// or of a [`Kind::ProjectName`], and the id of a [`Kind::Project`].
    Argument(&'static str),
    Fixed(bool),
}

/// One field of the request.
#[derive(Debug)]
pub(crate) struct Field {
    pub(crate) name: &'static str,
    pub(crate) place: Place,
    pub(crate) source: Source,
}

const fn field(name: &'static str, place: Place, argument: &'static str) -> Field {
    Field {
        name,
        place,
        source: Source::Argument(argument),
    }
}

const fn fixed(name: &'static str, value: bool) -> Field {
    Field {
        name,
        place: Place::Body,
        source: Source::Fixed(value),
    }
}

/// The part of the body that changes to ask the same route for a preview.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Preview {
    pub(crate) field: &'static str,
    pub(crate) value: bool,
}

const DRY_RUN: Option<Preview> = Some(Preview {
    field: "dry_run",
    value: true,
});

/// How a run is taken back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Undo {
    /// Page by page, from the wiki's checkpoints.
    Checkpoint,
    /// By running the operation the other way.
    Inverse,
    /// It deletes and changes nobody's content, so there is nothing to take back.
    NotNeeded,
    /// It changes something and there is no way back.
    None,
}

impl Undo {
    const fn name(self) -> &'static str {
        match self {
            Self::Checkpoint => "checkpoint",
            Self::Inverse => "inverse",
            Self::NotNeeded => "not_needed",
            Self::None => "none",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Confirmation {
    Button,
    /// The person types the value this field of the proposal's `target` has.
    Typed(&'static str),
}

impl Confirmation {
    const fn name(self) -> &'static str {
        match self {
            Self::Button => "button",
            Self::Typed(_) => "typed",
        }
    }
}

/// What the engine checks beyond the arguments and the scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Check {
    None,
    /// This flag reaches past the open project, so a turn that has one refuses it.
    NotFromAProject(&'static str),
    /// The write still waits for a decision.
    PendingWrite,
    MergeProject,
    RenameProject,
    MoveProject,
}

#[derive(Debug)]
pub(crate) struct Operation {
    pub(crate) id: &'static str,
    pub(crate) group: Group,
    /// The operation in the words a person asks with, for whoever may not run
    /// it: the model does not know that "lint" is one unless it is told.
    pub(crate) spoken: &'static str,
    /// What it does, for the model.
    pub(crate) description: &'static str,
    pub(crate) arguments: &'static [Argument],
    pub(crate) reach: Reach,
    /// What the route asks for. The route decides; this only says what to offer.
    pub(crate) permission: Capability,
    pub(crate) method: &'static str,
    pub(crate) path: &'static str,
    pub(crate) request: &'static [Field],
    pub(crate) preview: Option<Preview>,
    pub(crate) undo: Undo,
    pub(crate) confirmation: Confirmation,
    /// The route's answer has a secret, shown once. Its value never passes
    /// through here: this only tells the interface to treat the answer as one.
    pub(crate) secret: bool,
    pub(crate) check: Check,
}

const WORKSPACE: Argument = Argument::optional("workspace", Kind::Workspace, None);
const PROJECT_NAME: Argument = Argument::optional("project", Kind::ProjectName, None);
/// Longest project reference taken from the model.
const PROJECT_MAX_CHARS: Option<usize> = Some(300);
/// Longest name the assistant proposes for a project or a workspace.
const NEW_NAME_MAX_CHARS: Option<usize> = Some(100);

use Place::{Body, Path, Query};

pub(crate) const CATALOG: &[Operation] = &[
    Operation {
        id: "lint",
        group: Group::Maintenance,
        spoken: "lint",
        description: "check a project's pages for problems",
        arguments: &[
            WORKSPACE,
            PROJECT_NAME,
            Argument::optional("no_llm", Kind::Flag, None),
        ],
        reach: Reach::Project,
        permission: Capability::Admin,
        method: "POST",
        path: "/admin/lint",
        request: &[
            field("workspace", Body, "workspace"),
            field("project", Body, "project"),
            fixed("dry_run", false),
            field("no_llm", Body, "no_llm"),
        ],
        preview: DRY_RUN,
        undo: Undo::Checkpoint,
        confirmation: Confirmation::Button,
        secret: false,
        check: Check::None,
    },
    Operation {
        id: "reorg",
        group: Group::Maintenance,
        spoken: "reorganize",
        description: "move sessions to the project of the folder they ran in",
        arguments: &[],
        reach: Reach::Server,
        permission: Capability::Admin,
        method: "POST",
        path: "/admin/reorg",
        request: &[fixed("dry_run", false)],
        preview: DRY_RUN,
        undo: Undo::None,
        confirmation: Confirmation::Button,
        secret: false,
        check: Check::None,
    },
    Operation {
        id: "compact",
        group: Group::Maintenance,
        spoken: "compact",
        description: "rebuild the search indexes and shrink the database file",
        arguments: &[],
        reach: Reach::Server,
        permission: Capability::Admin,
        method: "POST",
        path: "/admin/compact",
        request: &[fixed("confirm", true), fixed("background", true)],
        preview: None,
        undo: Undo::NotNeeded,
        confirmation: Confirmation::Button,
        secret: false,
        check: Check::None,
    },
    Operation {
        id: "embed",
        group: Group::Maintenance,
        spoken: "embed",
        description: "compute the vectors that search by meaning uses",
        arguments: &[
            WORKSPACE,
            PROJECT_NAME,
            Argument::optional("reembed", Kind::Flag, None),
            Argument::optional("all_projects", Kind::Flag, None),
        ],
        reach: Reach::Project,
        permission: Capability::Admin,
        method: "POST",
        path: "/admin/embed",
        request: &[
            field("workspace", Body, "workspace"),
            field("project", Body, "project"),
            field("reembed", Body, "reembed"),
            fixed("dry_run", false),
            field("all_projects", Body, "all_projects"),
        ],
        preview: DRY_RUN,
        undo: Undo::NotNeeded,
        confirmation: Confirmation::Button,
        secret: false,
        check: Check::NotFromAProject("all_projects"),
    },
    Operation {
        id: "forget_sweep",
        group: Group::Maintenance,
        spoken: "forget sweep",
        description: "remove expired and faded memory of a project",
        arguments: &[WORKSPACE, PROJECT_NAME],
        reach: Reach::Project,
        permission: Capability::Admin,
        method: "POST",
        path: "/admin/forget-sweep",
        request: &[
            field("workspace", Body, "workspace"),
            field("project", Body, "project"),
            fixed("dry_run", false),
        ],
        preview: DRY_RUN,
        undo: Undo::None,
        confirmation: Confirmation::Button,
        secret: false,
        check: Check::None,
    },
    Operation {
        id: "commit",
        group: Group::Maintenance,
        spoken: "commit",
        description: "save a checkpoint of the wiki",
        arguments: &[Argument::required("message", Kind::Text, Some(200))],
        reach: Reach::Server,
        permission: Capability::Admin,
        method: "POST",
        path: "/admin/commit",
        request: &[field("message", Body, "message")],
        preview: None,
        undo: Undo::NotNeeded,
        confirmation: Confirmation::Button,
        secret: false,
        check: Check::None,
    },
    Operation {
        id: "approve_pending",
        group: Group::Proposal,
        spoken: "approve a pending write",
        description: "apply a pending write to its page",
        arguments: &[
            WORKSPACE,
            PROJECT_NAME,
            Argument::required("id", Kind::PendingId, None),
        ],
        reach: Reach::Project,
        permission: Capability::Admin,
        method: "POST",
        path: "/admin/pending-writes/{id}/approve",
        request: &[
            field("workspace", Query, "workspace"),
            field("project", Query, "project"),
            field("id", Path, "id"),
        ],
        preview: None,
        undo: Undo::Checkpoint,
        confirmation: Confirmation::Button,
        secret: false,
        check: Check::PendingWrite,
    },
    Operation {
        id: "reject_pending",
        group: Group::Proposal,
        spoken: "reject a pending write",
        description: "discard a pending write",
        arguments: &[
            WORKSPACE,
            PROJECT_NAME,
            Argument::required("id", Kind::PendingId, None),
            Argument::optional("reason", Kind::Text, Some(500)),
        ],
        reach: Reach::Project,
        permission: Capability::Admin,
        method: "POST",
        path: "/admin/pending-writes/{id}/reject",
        request: &[
            field("workspace", Query, "workspace"),
            field("project", Query, "project"),
            field("id", Path, "id"),
            field("reason", Body, "reason"),
        ],
        preview: None,
        undo: Undo::None,
        confirmation: Confirmation::Button,
        secret: false,
        check: Check::PendingWrite,
    },
    Operation {
        id: "merge_project",
        group: Group::Project,
        spoken: "merge projects",
        description: "join two projects of one workspace, such as two that answer to the same \
                      name: `from` goes away and everything it has moves into `into`",
        arguments: &[
            WORKSPACE,
            Argument::required("from", Kind::Project, PROJECT_MAX_CHARS),
            Argument::required("into", Kind::Project, PROJECT_MAX_CHARS),
        ],
        reach: Reach::TwoProjects,
        permission: Capability::Admin,
        method: "POST",
        path: "/admin/merge-project",
        request: &[
            field("workspace", Body, "workspace"),
            field("from_project_id", Body, "from"),
            field("into_project_id", Body, "into"),
            fixed("confirm", true),
        ],
        // Not `dry_run`: without the confirmation this route only counts.
        preview: Some(Preview {
            field: "confirm",
            value: false,
        }),
        undo: Undo::None,
        confirmation: Confirmation::Typed("from"),
        secret: false,
        check: Check::MergeProject,
    },
    Operation {
        id: "rename_project",
        group: Group::Project,
        spoken: "rename a project",
        description: "give a project another name",
        arguments: &[
            WORKSPACE,
            Argument::optional("project", Kind::Project, PROJECT_MAX_CHARS),
            Argument::required("to", Kind::NewName, NEW_NAME_MAX_CHARS),
        ],
        reach: Reach::Project,
        permission: Capability::Admin,
        method: "POST",
        path: "/admin/rename-project",
        request: &[
            field("workspace", Body, "workspace"),
            field("project_id", Body, "project"),
            field("to", Body, "to"),
        ],
        preview: None,
        undo: Undo::Inverse,
        confirmation: Confirmation::Button,
        secret: false,
        check: Check::RenameProject,
    },
    Operation {
        id: "move_project",
        group: Group::Project,
        spoken: "move a project to another workspace",
        description: "take a project, whole, to another workspace; joining it to a project is \
                      merge_project",
        arguments: &[
            WORKSPACE,
            Argument::optional("project", Kind::Project, PROJECT_MAX_CHARS),
            Argument::required("to_workspace", Kind::NewName, NEW_NAME_MAX_CHARS),
        ],
        reach: Reach::Project,
        permission: Capability::Admin,
        method: "POST",
        path: "/admin/move-project",
        request: &[
            field("from_workspace", Body, "workspace"),
            field("project_id", Body, "project"),
            field("to_workspace", Body, "to_workspace"),
            fixed("confirm", true),
        ],
        preview: None,
        undo: Undo::Inverse,
        confirmation: Confirmation::Button,
        secret: false,
        check: Check::MoveProject,
    },
];

pub(crate) fn find(id: &str) -> Option<&'static Operation> {
    CATALOG.iter().find(|operation| operation.id == id)
}

/// The checked arguments of one call, by name. A missing optional text is
/// empty and a missing flag is `false`; a missing workspace or project is
/// absent, for the engine to fill in from the open project.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Values(BTreeMap<&'static str, Value>);

impl Values {
    pub(crate) fn text(&self, name: &str) -> Option<&str> {
        self.0.get(name).and_then(Value::as_str)
    }

    pub(crate) fn flag(&self, name: &str) -> bool {
        self.0.get(name).and_then(Value::as_bool).unwrap_or(false)
    }

    pub(crate) fn set(&mut self, name: &'static str, value: impl Into<Value>) {
        self.0.insert(name, value.into());
    }
}

impl Operation {
    /// Check the arguments of a call. The error names the field and is for the
    /// model.
    pub(crate) fn read(&self, params: Value) -> Result<Values, String> {
        let Value::Object(mut params) = params else {
            return Err("invalid params: an object is needed".to_owned());
        };
        let known = |key: &String| self.arguments.iter().any(|known| known.name == *key);
        if !params.keys().all(known) {
            // The name that was sent may come from a page: it is not repeated.
            return Err(format!(
                "invalid params: `{}` was called with a field it does not have; {}",
                self.id,
                self.fields()
            ));
        }
        let mut values = Values::default();
        for argument in self.arguments {
            let name = argument.name;
            let place = matches!(
                argument.kind,
                Kind::Workspace | Kind::ProjectName | Kind::Project
            );
            let value = match params.remove(name) {
                // Models write `null` for a scope they leave out.
                Some(Value::Null) if place && !argument.required => None,
                value => value,
            };
            match (argument.kind, value) {
                (_, None) if argument.required => {
                    return Err(format!("invalid params: `{name}` is required"));
                }
                (Kind::Flag, None) => values.set(name, false),
                (_, None) if place => {}
                (_, None) => values.set(name, ""),
                (Kind::Flag, Some(Value::Bool(value))) => values.set(name, value),
                (Kind::Flag, Some(_)) => {
                    return Err(format!("invalid params: `{name}` must be true or false"));
                }
                (_, Some(Value::String(value))) => {
                    values.set(name, argument.checked(value)?);
                }
                (_, Some(_)) => return Err(format!("invalid params: `{name}` must be text")),
            }
        }
        Ok(values)
    }

    /// The proposal's `body`, from the values once the names were resolved.
    pub(crate) fn body(&self, values: &Values) -> Value {
        let fields = self.request.iter().map(|field| {
            let value = match field.source {
                Source::Fixed(value) => Value::Bool(value),
                Source::Argument(name) => values.0.get(name).cloned().unwrap_or(Value::Null),
            };
            (field.name.to_owned(), value)
        });
        Value::Object(fields.collect())
    }

    fn fields(&self) -> String {
        let names = self.arguments.iter();
        let names: Vec<String> = names.map(|known| format!("`{}`", known.name)).collect();
        match names.as_slice() {
            [] => "it takes none".to_owned(),
            names => format!("the fields are {}", names.join(", ")),
        }
    }

    fn signature(&self) -> String {
        let arguments: Vec<String> = self
            .arguments
            .iter()
            .map(|argument| {
                let mark = if argument.required { "" } else { "?" };
                format!("{}{mark}", argument.name)
            })
            .collect();
        format!("{} {{{}}}", self.id, arguments.join(", "))
    }

    /// What the interface needs to draw the card and to run it.
    fn described(&self) -> Value {
        let arguments: Vec<Value> = self
            .arguments
            .iter()
            .map(|argument| {
                json!({
                    "name": argument.name,
                    "type": argument.kind.name(),
                    "required": argument.required,
                    "max_chars": argument.max_chars,
                })
            })
            .collect();
        let request: Vec<Value> = self
            .request
            .iter()
            .map(|field| {
                let mut described = json!({"name": field.name, "in": field.place.name()});
                match field.source {
                    Source::Argument(name) => described["argument"] = json!(name),
                    Source::Fixed(value) => described["value"] = json!(value),
                }
                described
            })
            .collect();
        let preview = self
            .preview
            .map(|preview| json!({ preview.field: preview.value }));
        let typed = match self.confirmation {
            Confirmation::Typed(field) => Some(field),
            Confirmation::Button => None,
        };
        json!({
            "id": self.id,
            "group": self.group.name(),
            "description": self.description,
            "arguments": arguments,
            "scope": self.reach.name(),
            "permission": permission_name(self.permission),
            "method": self.method,
            "path": self.path,
            "request": request,
            "preview": preview,
            "undo": self.undo.name(),
            "confirmation": self.confirmation.name(),
            "typed_field": typed,
            "secret": self.secret,
        })
    }
}

impl Argument {
    fn checked(&self, value: String) -> Result<String, String> {
        let name = self.name;
        // The text of a required argument is what the operation is about, so
        // blanks around it are not part of it. A new name is taken as it came
        // or refused: below, blanks around it are an error.
        let value = if self.required && !matches!(self.kind, Kind::PendingId | Kind::NewName) {
            value.trim().to_owned()
        } else {
            value
        };
        let long = self
            .max_chars
            .is_some_and(|max| value.chars().nth(max).is_some());
        let blank = self.required && self.kind != Kind::PendingId && value.trim().is_empty();
        if let Some(max) = self.max_chars
            && (long || blank)
        {
            let rule = if self.required {
                "must be non-empty and at most"
            } else {
                "must be at most"
            };
            return Err(format!("{name} {rule} {max} characters"));
        }
        // The person confirms the name the card shows, so it has to be the one
        // that is sent.
        if self.kind == Kind::NewName && (value.contains('/') || shown_name(&value) != value) {
            return Err(format!(
                "{name} must have no '/', no line break, no double quote, no invisible \
                 character, and no space at its ends or next to another"
            ));
        }
        Ok(value)
    }
}

/// A name as the engine's own sentence shows it: on one line, with single
/// spaces, and with nothing that is not seen, turns the direction of the text
/// or closes the quotes around it.
pub(crate) fn shown_name(name: &str) -> String {
    let seen: String = name
        .chars()
        .filter(|letter| letter.is_whitespace() || !is_invisible(*letter))
        .map(|letter| if letter == '"' { '\'' } else { letter })
        .collect();
    seen.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Control and format characters, and those that Unicode says to show as
/// nothing (`Default_Ignorable_Code_Point`) or that are drawn blank.
fn is_invisible(letter: char) -> bool {
    letter.is_control()
        || matches!(
            letter,
            '\u{ad}'
                | '\u{34f}'
                | '\u{61c}'
                | '\u{115f}'..='\u{1160}'
                | '\u{17b4}'..='\u{17b5}'
                | '\u{180b}'..='\u{180f}'
                | '\u{200b}'..='\u{200f}'
                | '\u{202a}'..='\u{202e}'
                | '\u{2060}'..='\u{206f}'
                | '\u{2800}'
                | '\u{3164}'
                | '\u{fe00}'..='\u{fe0f}'
                | '\u{feff}'
                | '\u{ffa0}'
                | '\u{fff0}'..='\u{fffb}'
                | '\u{1bca0}'..='\u{1bca3}'
                | '\u{1d173}'..='\u{1d17a}'
                | '\u{e0000}'..='\u{e0fff}'
        )
}

const fn permission_name(permission: Capability) -> &'static str {
    match permission {
        Capability::NormalRead => "read",
        Capability::NormalWrite => "write",
        Capability::SkipAdmissionChain => "skip_admission_chain",
        Capability::Admin => "admin",
        Capability::UserManagement => "user_management",
        Capability::RedactionExemption => "redaction_exemption",
    }
}

/// Who asks, as the `/admin` gate sees them.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Permissions {
    pub(crate) level: AuthLevel,
    pub(crate) distinguishes_operators: bool,
}

impl Permissions {
    /// The same decision as `require_root_for_multiuser_admin`: whether the
    /// server tells operators apart is read on each request. When that cannot
    /// be read the request fails, rather than offering an operation by mistake.
    pub(crate) async fn of(
        state: &WebState,
        level: Option<AuthLevel>,
    ) -> Result<Self, Box<Response>> {
        match state
            .reader
            .distinguishes_operators(state.trusted_proxy_identity)
            .await
        {
            Ok(distinguishes_operators) => Ok(Self {
                level: level.unwrap_or(AuthLevel::Anonymous),
                distinguishes_operators,
            }),
            Err(error) => {
                tracing::error!(%error, "assistant admin authorization could not determine operators");
                Err(Box::new(super::api::json_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "admin authorization unavailable: could not verify user configuration",
                )))
            }
        }
    }

    pub(crate) fn allows(self, permission: Capability) -> bool {
        self.level
            .authorize(permission, self.distinguishes_operators)
            .is_ok()
    }

    /// The operations this person may run.
    pub(crate) fn offered(self) -> impl Iterator<Item = &'static Operation> {
        CATALOG
            .iter()
            .filter(move |operation| self.allows(operation.permission))
    }

    /// The others, in the words a person asks with.
    pub(crate) fn withheld(self) -> Vec<&'static str> {
        CATALOG
            .iter()
            .filter(|operation| !self.allows(operation.permission))
            .map(|operation| operation.spoken)
            .collect()
    }
}

/// The prompt lines of the tool that proposes `operations`, one line each.
/// Empty when there are none. It takes any part of the catalog.
pub(crate) fn tool_lines(operations: impl Iterator<Item = &'static Operation>) -> String {
    let lines: String = operations
        .map(|operation| format!("  {} — {}\n", operation.signature(), operation.description))
        .collect();
    if lines.is_empty() {
        return lines;
    }
    format!(
        "- propose_operation {{operation, params, summary?}} — propose one server operation. \
         Each line is an operation, its params and what it does:\n{lines}"
    )
}

/// `GET /api/v1/assistant/operations` — the operations the person may run, with
/// all that is needed to show and run a proposed one. Someone who may run none
/// gets an empty list.
pub(super) async fn operations_handler(
    State(state): State<Arc<WebState>>,
    auth: Option<Extension<AuthLevel>>,
) -> Response {
    let permissions = match Permissions::of(&state, auth.map(|Extension(level)| level)).await {
        Ok(permissions) => permissions,
        Err(response) => return *response,
    };
    let operations: Vec<Value> = permissions.offered().map(Operation::described).collect();
    super::api::with_no_store(Json(json!({ "operations": operations })).into_response())
}
