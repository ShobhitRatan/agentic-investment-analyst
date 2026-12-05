import createClient from "openapi-fetch";

import type { paths } from "./schema";

/** Empty base URL: the Vite dev server proxies /api to the backend. Set VITE_API_URL otherwise. */
export const API_BASE: string = import.meta.env.VITE_API_URL ?? "";

export const api = createClient<paths>({ baseUrl: API_BASE });

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

/** FastAPI errors are `{detail: string}` or `{detail: [{msg, loc}]}`. */
function describe(error: unknown, fallback: string): string {
  if (error && typeof error === "object" && "detail" in error) {
    const detail = (error as { detail: unknown }).detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail
        .map((d) => (d && typeof d === "object" && "msg" in d ? String((d as { msg: unknown }).msg) : String(d)))
        .join("; ");
    }
  }
  return fallback;
}

/** Return `data`, or throw an ApiError carrying the server's message. */
export function unwrap<T>(result: { data?: T; error?: unknown; response: Response }): T {
  if (result.data !== undefined && result.response.ok) return result.data;
  const status = result.response.status;
  throw new ApiError(status, describe(result.error, `Request failed (${status} ${result.response.statusText})`));
}
