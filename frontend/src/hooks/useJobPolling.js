import { useEffect, useState } from "react";
import { getJob } from "../services/api";

export function useJobPolling(id) {
  const [state, setState] = useState({});
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    let timer;
    async function poll() {
      try {
        const job = await getJob(id, controller.signal);
        if (controller.signal.aborted) return;
        setState({ id, job });
        if (!["completed", "failed"].includes(job.status)) timer = setTimeout(poll, 900);
      } catch (error) {
        if (!controller.signal.aborted) setState({ id, error: error.message });
      }
    }
    poll();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [id, attempt]);
  return {
    ...(state.id === id ? state : {}),
    retry: () => { setState({}); setAttempt((value) => value + 1); },
  };
}
