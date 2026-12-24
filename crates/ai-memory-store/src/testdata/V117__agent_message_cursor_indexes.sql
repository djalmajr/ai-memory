-- Keyset cursor predicates need a range on (scope, created_at, id). The
-- older indexes stop at created_at and cannot provide the id tie-break as a
-- range bound. These indexes cover both mailbox directions and all states.
CREATE INDEX IF NOT EXISTS idx_agent_messages_inbox_cursor
    ON agent_messages(to_workspace_id, to_project_id, created_at, id);

CREATE INDEX IF NOT EXISTS idx_agent_messages_outbox_cursor
    ON agent_messages(from_workspace_id, from_project_id, created_at, id);
