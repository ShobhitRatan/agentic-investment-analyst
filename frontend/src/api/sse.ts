import { useQueryClient } from "@tanstack/react-query";
import { useEffect } from "react";

import { useAnalysisStore } from "../store/analysis";
import { API_BASE } from "./client";
import { AGENT_EVENT_TYPES, type AgentEvent } from "./types";

/**
 * Subscribe to a run's Server-Sent Events and append them to the analysis store.
 * EventSource reconnects on its own and sends Last-Event-ID, so the server replays only newer
 * events; the store also drops duplicates by seq.
 */
export function useAnalysisStream(runId: string | undefined): void {
  const addEvent = useAnalysisStore((s) => s.addEvent);
  const setConnected = useAnalysisStore((s) => s.setConnected);
  const queryClient = useQueryClient();

  useEffect(() => {
    if (!runId) return;
    const already = useAnalysisStore.getState().events[runId] ?? [];
    if (already.some((e) => e.type === "final")) return; // finished: nothing more to stream

    const source = new EventSource(`${API_BASE}/api/analysis/${runId}/stream`);
    const onEvent = (message: MessageEvent<string>) => {
      try {
        const event = JSON.parse(message.data) as AgentEvent;
        addEvent(event);
        if (event.type === "ticker_finished" || event.type === "final") {
          void queryClient.invalidateQueries({ queryKey: ["latest"] }); // new report(s) stored
        }
        if (event.type === "final") {
          source.close();
          setConnected(runId, false);
          void queryClient.invalidateQueries({ queryKey: ["analysis", runId] });
        }
      } catch {
        // ignore malformed frames; the run result is still fetched by useAnalysisRun
      }
    };
    source.onopen = () => setConnected(runId, true);
    source.onerror = () => setConnected(runId, false);
    for (const type of AGENT_EVENT_TYPES) source.addEventListener(type, onEvent as EventListener);
    return () => {
      source.close();
      setConnected(runId, false);
    };
  }, [runId, addEvent, setConnected, queryClient]);
}
