package harness

import (
	"context"
	"encoding/json"
	"iter"
	"sync/atomic"
	"testing"

	"github.com/Autumn-27/norma/llm"
	"github.com/Autumn-27/norma/permission"
	"github.com/Autumn-27/norma/tool"
)

// TestStreamingToolExecutionWaitsForCompleteResponse proves tool calls are
// staged until the provider has supplied the final stop reason. This prevents a
// max_tokens or malformed response from producing irreversible side effects.
func TestStreamingToolExecutionWaitsForCompleteResponse(t *testing.T) {
	ran := make(chan string, 4)
	var premature atomic.Bool
	probe := tool.Build(tool.Spec{
		Name: "probe",
		Schema: map[string]any{
			"type":       "object",
			"properties": map[string]any{"id": map[string]any{"type": "string"}},
		},
		ReadOnly:   func(json.RawMessage) bool { return true },
		Concurrent: func(json.RawMessage) bool { return true },
		Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
			return permission.Allowed()
		},
		Run: func(_ context.Context, in json.RawMessage, _ *tool.ToolContext) (tool.Result, error) {
			var v struct {
				ID string `json:"id"`
			}
			json.Unmarshal(in, &v)
			ran <- v.ID
			return tool.Text("ok"), nil
		},
	})

	var turn int32
	callModel := func(_ context.Context, _ llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
		n := atomic.AddInt32(&turn, 1)
		return func(yield func(llm.StreamEvent, error) bool) {
			if n > 1 { // second turn: finish.
				yield(llm.StreamEvent{Type: llm.SETextDelta, Text: "done"}, nil)
				yield(llm.StreamEvent{Type: llm.SEMessageDelta, StopReason: "end_turn"}, nil)
				yield(llm.StreamEvent{Type: llm.SEMessageStop}, nil)
				return
			}
			yield(llm.StreamEvent{Type: llm.SEToolUseStart, ToolID: "a", ToolName: "probe"}, nil)
			yield(llm.StreamEvent{Type: llm.SEToolInputJSON, Text: `{"id":"a"}`}, nil)
			// Starting B finalizes A's argument bytes, but neither tool may run yet.
			yield(llm.StreamEvent{Type: llm.SEToolUseStart, ToolID: "b", ToolName: "probe"}, nil)
			yield(llm.StreamEvent{Type: llm.SEToolInputJSON, Text: `{"id":"b"}`}, nil)
			select {
			case <-ran:
				premature.Store(true)
			default:
			}
			yield(llm.StreamEvent{Type: llm.SEMessageDelta, StopReason: "tool_use"}, nil)
			yield(llm.StreamEvent{Type: llm.SEMessageStop}, nil)
		}
	}

	in := QueryInput{
		Messages:       []llm.Message{llm.UserText("go")},
		Tools:          tool.NewRegistry(probe),
		PermissionMode: permission.ModeBypass,
	}

	term := drain(t, in, QueryDeps{CallModel: callModel})
	if premature.Load() {
		t.Fatal("tool executed before the model response was complete")
	}
	if term == nil || term.Reason != ReasonCompleted {
		t.Fatalf("terminal=%+v", term)
	}
	// Both probes produced tool_results, paired in order after the response ended.
	results := term.Messages[2].Content
	if len(results) != 2 || results[0].ToolUseID != "a" || results[1].ToolUseID != "b" {
		t.Fatalf("results=%+v", results)
	}
}
