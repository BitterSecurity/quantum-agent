//! `TodoListMiddleware` (`langchain/agents/middleware/todo.py`): the `write_todos` tool, the
//! `todos` state key, the planning system prompt, and the parallel-call guard.

use std::sync::Arc;

use quantum_agent::prelude::*;
use quantum_agent::pycompat::py_repr;
use quantum_agent_llm::messages;
use serde_json::{Map, Value, json};

use crate::agents::messages::{msg_list, tool_message};
use crate::agents::{
    Fut, HookOut, Middleware, ModelCall, ModelResult, Next, content_blocks, system_message,
};
use quantum_agent_llm::tool::{ToolOutput, ToolRef, tool_fn};

pub const WRITE_TODOS_TOOL_DESCRIPTION: &str = "Use this tool to create and manage a structured task list for your current work session. This helps you track progress and organize complex tasks.\n\nOnly use this tool if you think it will be helpful in staying organized. If the user's request is trivial and takes less than 3 steps, it is better to NOT use this tool and just do the task directly.\n\n## When to Use This Tool\n\nUse this tool in these scenarios:\n\n1. Complex multi-step tasks - When a task requires 3 or more distinct steps or actions\n2. Non-trivial and complex tasks - Tasks that require careful planning or multiple operations\n3. User explicitly requests todo list - When the user directly asks you to use the todo list\n4. User provides multiple tasks - When users provide a list of things to be done (numbered or comma-separated)\n5. The plan may need future revisions or updates based on results from the first few steps\n\n## How to Use This Tool\n\n1. When you start working on a task - Mark it as in_progress BEFORE beginning work.\n2. After completing a task - Mark it as completed and add any new follow-up tasks discovered during implementation.\n3. You can also update future tasks, such as deleting them if they are no longer necessary, or adding new tasks that are necessary. Don't change previously completed tasks.\n4. You can make several updates to the todo list at once. For example, when you complete a task, you can mark the next task you need to start as in_progress.\n\n## When NOT to Use This Tool\n\nIt is important to skip using this tool when:\n1. There is only a single, straightforward task\n2. The task is trivial and tracking it provides no benefit\n3. The task can be completed in less than 3 trivial steps\n4. The task is purely conversational or informational\n\n## Task States and Management\n\n1. **Task States**: Use these states to track progress:\n    - pending: Task not yet started\n    - in_progress: Currently working on (you can have multiple tasks in_progress at a time if they are not related to each other and can be run in parallel)\n    - completed: Task finished successfully\n\n2. **Task Management**:\n    - Update task status in real-time as you work\n    - Mark tasks complete IMMEDIATELY after finishing (don't batch completions)\n    - Complete current tasks before starting new ones\n    - Remove tasks that are no longer relevant from the list entirely\n    - IMPORTANT: When you write this todo list, you should mark your first task (or tasks) as in_progress immediately!.\n    - IMPORTANT: Unless all tasks are completed, you should always have at least one task in_progress.\n\n3. **Task Completion Requirements**:\n    - ONLY mark a task as completed when you have FULLY accomplished it\n    - If you encounter errors, blockers, or cannot finish, keep the task as in_progress\n    - When blocked, create a new task describing what needs to be resolved\n    - Never mark a task as completed if:\n        - There are unresolved issues or errors\n        - Work is partial or incomplete\n        - You encountered blockers that prevent completion\n        - You couldn't find necessary resources or dependencies\n        - Quality standards haven't been met\n\n4. **Task Breakdown**:\n    - Create specific, actionable items\n    - Break complex tasks into smaller, manageable steps\n    - Use clear, descriptive task names\n\nBeing proactive with task management ensures you complete all requirements successfully\nRemember: If you only need to make a few tool calls to complete a task, and it is clear what you need to do, it is better to just do the task directly and NOT call this tool at all.\n\n## When You Finish\n\n`write_todos` tracks your work; it does not deliver the answer. Whatever the user asked for \u{2014} computations, summaries, comparisons, data \u{2014} must appear as text content in a message after your final `write_todos` call. Marking the last todo complete is not itself an answer to the user.";

pub const WRITE_TODOS_SYSTEM_PROMPT: &str = "## `write_todos`\n\nYou have access to the `write_todos` tool to help you manage and plan complex objectives.\nUse this tool for complex objectives to ensure that you are tracking each necessary step.\nThis tool is very helpful for planning complex objectives, and for breaking down these larger complex objectives into smaller steps.\n\nIt is critical that you mark todos as completed as soon as you are done with a step. Do not batch up multiple steps before marking them as completed.\nFor simple objectives that only require a few steps, it is better to just complete the objective directly and NOT use this tool.\nWriting todos takes time and tokens, use it when it is helpful for managing complex many-step problems! But not for simple few-step requests.\n\n## Important To-Do List Usage Notes to Remember\n\n- The `write_todos` tool should never be called multiple times in parallel.\n- Don't be afraid to revise the To-Do list as you go. New information may reveal new tasks that need to be done, or old tasks that are irrelevant.\n\n## Finishing a task\n\nWhen you finish all work, write your final answer in the message AFTER your last `write_todos` call \u{2014} not in the same turn as that call. Start the final message with the substantive content the user asked for \u{2014} the data, computation, summary, or analysis. The user wants the result, not confirmation that the work is done.";

/// `write_todos`'s pydantic `tool_call_schema` (with `$defs`), for token counting.
pub fn write_todos_count_params() -> Value {
    json!({"$defs": {"Todo": {"description": "A single todo item with content and status.", "properties": {"content": {"title": "Content", "type": "string"}, "status": {"enum": ["pending", "in_progress", "completed"], "title": "Status", "type": "string"}}, "required": ["content", "status"], "title": "Todo", "type": "object"}}, "properties": {"todos": {"items": {"$ref": "#/$defs/Todo"}, "title": "Todos", "type": "array"}}, "required": ["todos"], "type": "object"})
}

pub fn write_todos_tool() -> ToolRef {
    tool_fn(
        "write_todos",
        WRITE_TODOS_TOOL_DESCRIPTION,
        json!({"properties": {"todos": {"items": {"description": "A single todo item with content and status.", "properties": {"content": {"type": "string"}, "status": {"enum": ["pending", "in_progress", "completed"], "type": "string"}}, "required": ["content", "status"], "type": "object"}, "type": "array"}}, "required": ["todos"], "title": "WriteTodosInput", "type": "object"}),
        |a, rt| async move {
            // the validated `list[Todo]`: each TypedDict in field order
            let todos: Vec<Value> = a
                .get("todos")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .map(|t| json!({"content": t.get("content").cloned().unwrap_or(Value::Null), "status": t.get("status").cloned().unwrap_or(Value::Null)}))
                .collect();
            let todos = Value::Array(todos);
            let msg = tool_message(format!("Updated todo list to {}", py_repr(&todos)), &rt.tool_call_id, None, "success");
            Ok::<_, Fail>(ToolOutput::Command(Command {
                update: vec![("todos".into(), CVal::json(todos)), ("messages".into(), CVal::Seq(Arc::new(vec![Arc::new(msg)])))],
                update_dict: true,
                ..Default::default()
            }))
        },
    )
    .into_ref()
}

pub struct TodoListMiddleware;

impl Middleware for TodoListMiddleware {
    fn name(&self) -> String {
        "TodoListMiddleware".into()
    }
    fn tools(&self) -> Vec<ToolRef> {
        vec![write_todos_tool()]
    }
    fn channels(&self) -> Vec<(String, StateKey)> {
        vec![("todos".into(), Channel::LastValue.into())]
    }
    fn has_wrap_model_call(&self) -> bool {
        true
    }
    fn wrap_model_call<'a>(
        &'a self,
        mut req: ModelCall,
        next: Next<'a>,
    ) -> Fut<'a, Result<ModelResult, Fail>> {
        let mut blocks = if req.system.is_some() {
            content_blocks(req.system.as_ref())
        } else {
            Vec::new()
        };
        let text = if req.system.is_some() {
            format!("\n\n{WRITE_TODOS_SYSTEM_PROMPT}")
        } else {
            WRITE_TODOS_SYSTEM_PROMPT.to_string()
        };
        blocks.push(json!({"type": "text", "text": text}));
        req.system = Some(system_message(Value::Array(blocks)));
        next.run(req)
    }
    fn has_after_model(&self) -> bool {
        true
    }
    fn after_model<'a>(
        &'a self,
        state: &'a Map<String, Value>,
        _ctx: &'a NodeCtx,
    ) -> Fut<'a, Result<HookOut, Fail>> {
        Box::pin(async move {
            let msgs = msg_list(state.get("messages"));
            let Some(ai) = messages::last_ai(&msgs) else {
                return Ok(None);
            };
            let calls: Vec<_> = messages::tool_calls(ai)
                .into_iter()
                .filter(|c| c.name == "write_todos")
                .collect();
            if calls.len() <= 1 {
                return Ok(None);
            }
            let errs: Vec<Value> = calls
                .iter()
                .map(|c| tool_message("Error: The `write_todos` tool should never be called multiple times in parallel. Please call it only once per model invocation to update the todo list.", c.id_str(), None, "error"))
                .collect();
            Ok(Some(vec![("messages".into(), Value::Array(errs))]))
        })
    }
}
