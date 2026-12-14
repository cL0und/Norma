package harness

import (
	"context"
	"encoding/json"
	"strings"
	"sync"
	"testing"

	"github.com/Autumn-27/norma/llm"
	"github.com/Autumn-27/norma/permission"
	"github.com/Autumn-27/norma/tool"
)

type toolCallLog struct {
	mu     sync.Mutex
	inputs []string
}

func (l *toolCallLog) append(input string) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.inputs = append(l.inputs, input)
}

func (l *toolCallLog) snapshot() []string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return append([]string(nil), l.inputs...)
}

func countingTool(log *toolCallLog) tool.CoreTool {
	return tool.Build(tool.Spec{
		Name: "mutate",
		Schema: map[string]any{
			"type":       "object",
			"properties": map[string]any{"value": map[string]any{"type": "string"}},
			"required":   []any{"value"},
		},
		Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
			return permission.Allowed()
		},
		Run: func(_ context.Context, input json.RawMessage, _ *tool.ToolContext) (tool.Result, error) {
			log.append(string(input))
			return tool.Text("executed"), nil
		},
	})
}

func maxTokensToolTurn(id, input string) []llm.StreamEvent {
	return []llm.StreamEvent{
		{Type: llm.SEToolUseStart, ToolID: id, ToolName: "mutate"},
		{Type: llm.SEToolInputJSON, Text: input},
		{Type: llm.SEMessageDelta, StopReason: "max_tokens"},
		{Type: llm.SEMessageStop},
	}
}

func runAndCapture(t *testing.T, in QueryInput, deps QueryDeps) (*Terminal, []Event) {
	t.Helper()
	var term *Terminal
	var events []Event
	for ev, err := range Query(context.Background(), in, deps) {
		if err != nil {
			t.Fatalf("event err: %v", err)
		}
		events = append(events, ev)
		if ev.Kind == KindResult {
			term = ev.Terminal
		}
	}
	if term == nil {
		t.Fatal("no terminal event")
	}
	return term, events
}

func assertDiscardedCallIsAuditOnly(t *testing.T, term *Terminal, events []Event, discardedID, discardedInput string) {
	t.Helper()
	for _, msg := range term.Messages {
		for _, block := range msg.Content {
			if block.ID == discardedID || string(block.Input) == discardedInput {
				t.Fatalf("discarded tool call leaked into model-visible history: %+v", term.Messages)
			}
		}
	}

	var sawUse, sawNotExecuted bool
	for _, ev := range events {
		if ev.Kind == KindToolUse && ev.ToolUse != nil && ev.ToolUse.ID == discardedID {
			sawUse = string(ev.ToolUse.Input) == discardedInput
		}
		if ev.Kind == KindToolResult && ev.ToolResult != nil && ev.ToolResult.ToolUseID == discardedID {
			sawNotExecuted = ev.ToolResult.IsError && strings.Contains(ev.ToolResult.Content[0].Text, "not executed")
		}
	}
	if !sawUse || !sawNotExecuted {
		t.Fatalf("discarded call was not preserved as an explicit audit-only event: use=%v result=%v", sawUse, sawNotExecuted)
	}
}

func TestMaxTokensToolCallIsNotExecutedAndCleanlyRetried(t *testing.T) {
	log := &toolCallLog{}
	rec := &capRecorder{}
	m := &scriptedModel{turns: [][]llm.StreamEvent{
		maxTokensToolTurn("discarded", `{"value":"must-not-run"}`),
		toolTurn("accepted", "mutate", `{"value":"run-once"}`),
		textTurn("done"),
	}}
	in := QueryInput{
		Messages:       []llm.Message{llm.UserText("go")},
		Tools:          tool.NewRegistry(countingTool(log)),
		PermissionMode: permission.ModeBypass,
		Recorder:       rec,
	}
	term, events := runAndCapture(t, in, QueryDeps{CallModel: m.call})

	if got := log.snapshot(); len(got) != 1 || got[0] != `{"value":"run-once"}` {
		t.Fatalf("tool executions=%q, want exactly the complete retry", got)
	}
	assertDiscardedCallIsAuditOnly(t, term, events, "discarded", `{"value":"must-not-run"}`)
	for _, msg := range rec.msgs {
		for _, block := range msg.Content {
			if block.ID == "discarded" {
				t.Fatalf("discarded response was persisted by Recorder: %+v", rec.msgs)
			}
		}
	}
}

func TestMalformedToolCallIsNotExecutedAndCleanlyRetried(t *testing.T) {
	log := &toolCallLog{}
	m := &scriptedModel{turns: [][]llm.StreamEvent{
		toolTurn("malformed", "mutate", `{"value":`),
		toolTurn("accepted", "mutate", `{"value":"valid"}`),
		textTurn("done"),
	}}
	in := QueryInput{
		Messages:       []llm.Message{llm.UserText("go")},
		Tools:          tool.NewRegistry(countingTool(log)),
		PermissionMode: permission.ModeBypass,
	}
	term, events := runAndCapture(t, in, QueryDeps{CallModel: m.call})

	if got := log.snapshot(); len(got) != 1 || got[0] != `{"value":"valid"}` {
		t.Fatalf("tool executions=%q, want exactly the valid retry", got)
	}
	assertDiscardedCallIsAuditOnly(t, term, events, "malformed", `{"value":`)
}

func TestNonStreamingMaxTokensToolCallIsNotExecuted(t *testing.T) {
	log := &toolCallLog{}
	discarded := syncToolTurn("discarded", "mutate", `{"value":"must-not-run"}`)
	discarded.stop = "max_tokens"
	m := &scriptedSyncModel{turns: []syncTurn{
		discarded,
		syncToolTurn("accepted", "mutate", `{"value":"run-once"}`),
		syncTextTurn("done"),
	}}
	in := QueryInput{
		Messages:       []llm.Message{llm.UserText("go")},
		Tools:          tool.NewRegistry(countingTool(log)),
		PermissionMode: permission.ModeBypass,
		NonStreaming:   true,
	}
	term, events := runAndCapture(t, in, QueryDeps{CallModelSync: m.call})

	if got := log.snapshot(); len(got) != 1 || got[0] != `{"value":"run-once"}` {
		t.Fatalf("tool executions=%q, want exactly the complete retry", got)
	}
	assertDiscardedCallIsAuditOnly(t, term, events, "discarded", `{"value":"must-not-run"}`)
}
