/**
 * URL safety checks: an SSRF guard for agent-owned URL tools.
 *
 * Port of hermes-agent `tools/url_safety.py`. It blocks fetches to private
 * and internal network addresses: cloud metadata endpoints
 * (169.254.169.254, metadata.google.internal), localhost services, RFC 1918
 * LANs, CGNAT/Tailscale ranges, multicast and reserved space.
 *
 * Semantics kept from the reference:
 *  - Only `http:` / `https:` are fetchable. Missing scheme or host is blocked.
 *  - It fails closed: DNS errors, unparseable resolved addresses and
 *    unexpected exceptions all block the request.
 *  - Every resolved address is checked, not just the first.
 *  - IPv4-mapped IPv6 (`::ffff:a.b.c.d`) is judged by its embedded IPv4.
 *  - IPv6 scope ids (`fe80::1%eth0`) are stripped before classification.
 *  - The `allowPrivate` toggle (env `BEE_ALLOW_PRIVATE_URLS`) lifts private-IP
 *    blocking. Cloud metadata hosts/IPs and the whole link-local range stay
 *    blocked regardless. That is the always-blocked floor.
 *  - `trustedPrivateHosts`: exact-match HTTPS hostnames that may resolve to
 *    private space (the reference hard-codes one QQ CDN host; here it is
 *    configurable and empty by default).
 *
 * Additions over the reference:
 *  - Structured verdicts (`checkUrlSafety` returns reason + resolved
 *    addresses) instead of a bare bool + log line.
 *  - Injectable resolver, so it is hermetic in tests and can be pinned to a
 *    custom DNS.
 *  - NAT64 (`64:ff9b::/96`) and 6to4 (`2002::/16`) addresses are judged by
 *    their embedded IPv4. Python's `ipaddress` treats `64:ff9b::7f00:1` as
 *    global, which is a bypass.
 *  - IPv6 outside global unicast `2000::/3` is blocked wholesale. This matches
 *    Python's `is_reserved` ∪ `is_private` ∪ link/site-local ∪ multicast
 *    without enumerating each range.
 *  - `createSafeFetch` re-validates every redirect hop with
 *    `redirect: "manual"`, which closes the redirect bypass the reference
 *    lists as a limitation for tools that own their HTTP client. It also drops
 *    credentials on cross-origin hops, refuses https→http downgrades by
 *    default, caps hops, and caps the response body for `safeUrlFetcher`.
 *
 * Known limitation (same as the reference): DNS rebinding (TOCTOU between
 * the check and the connection) can only be closed at the connection layer,
 * for example with an egress proxy.
 */

import { lookup } from "node:dns/promises";
import { isIP } from "node:net";
import { domainToASCII } from "node:url";

export interface ResolvedAddress {
  address: string;
  family: 4 | 6;
}

/** Resolve a hostname to all of its addresses. Throw on resolution failure. */
export type HostResolver = (hostname: string) => Promise<ResolvedAddress[]>;

export const defaultHostResolver: HostResolver = async (hostname) => {
  const results = await lookup(hostname, { all: true, verbatim: true });
  return results.map((r) => ({ address: r.address, family: r.family === 6 ? 6 : 4 }));
};

export type UrlSafetyReason =
  | "ok"
  | "invalid_url"
  | "unsupported_scheme"
  | "missing_host"
  | "blocked_hostname"
  | "metadata_address"
  | "private_address"
  | "dns_failure"
  | "unparseable_address"
  | "check_error";

export interface UrlSafetyVerdict {
  safe: boolean;
  reason: UrlSafetyReason;
  /** Human-readable explanation suitable for a tool error. */
  message: string;
  hostname?: string;
  /** Addresses the host resolved to (empty for blocked-before-DNS). */
  addresses: string[];
  /** The address that triggered a block, if any. */
  blockedAddress?: string;
  /** True when the URL passed only because of `allowPrivate` / trusted host. */
  privateAllowed?: boolean;
}

export interface UrlSafetyOptions {
  resolver?: HostResolver;
  /**
   * Allow private/internal resolution (corporate proxies, VPN benchmark
   * ranges). Defaults to `BEE_ALLOW_PRIVATE_URLS` when unset. The metadata
   * floor still applies.
   */
  allowPrivate?: boolean;
  /** Exact HTTPS hostnames allowed to resolve to private space. */
  trustedPrivateHosts?: Iterable<string>;
  /** Extra hostnames to always block (lowercase, exact). */
  extraBlockedHostnames?: Iterable<string>;
  env?: NodeJS.ProcessEnv;
}

// ---------------------------------------------------------------------------
// Address arithmetic
// ---------------------------------------------------------------------------

interface ParsedIp {
  family: 4 | 6;
  value: bigint;
}

function parseIpv4(text: string): bigint | undefined {
  const parts = text.split(".");
  if (parts.length !== 4) return undefined;
  let value = 0n;
  for (const part of parts) {
    if (!/^\d{1,3}$/.test(part)) return undefined;
    const n = Number(part);
    if (n > 255) return undefined;
    value = (value << 8n) | BigInt(n);
  }
  return value;
}

function parseIpv6(text: string): bigint | undefined {
  let input = text;
  // Embedded dotted IPv4 tail (::ffff:1.2.3.4).
  let tail: bigint | undefined;
  const lastColon = input.lastIndexOf(":");
  if (input.includes(".")) {
    tail = parseIpv4(input.slice(lastColon + 1));
    if (tail === undefined) return undefined;
    const hi = Number((tail >> 16n) & 0xffffn).toString(16);
    const lo = Number(tail & 0xffffn).toString(16);
    input = `${input.slice(0, lastColon + 1)}${hi}:${lo}`;
  }
  const doubleColon = input.split("::");
  if (doubleColon.length > 2) return undefined;
  const head = doubleColon[0] ? doubleColon[0].split(":") : [];
  const rest = doubleColon.length === 2 && doubleColon[1] ? doubleColon[1].split(":") : [];
  const missing = 8 - head.length - rest.length;
  if (doubleColon.length === 2 ? missing < 1 : missing !== 0) return undefined;
  const groups = [...head, ...Array<string>(doubleColon.length === 2 ? missing : 0).fill("0"), ...rest];
  let value = 0n;
  for (const group of groups) {
    if (!/^[0-9a-f]{1,4}$/i.test(group)) return undefined;
    value = (value << 16n) | BigInt(parseInt(group, 16));
  }
  return value;
}

/** Parse an IP literal (brackets and `%scope` tolerated). Undefined if not an IP. */
export function parseIpAddress(raw: string): ParsedIp | undefined {
  let text = raw.trim();
  if (text.startsWith("[") && text.endsWith("]")) text = text.slice(1, -1);
  const pct = text.indexOf("%");
  if (pct >= 0) text = text.slice(0, pct);
  const kind = isIP(text);
  if (kind === 4) {
    const value = parseIpv4(text);
    return value === undefined ? undefined : { family: 4, value };
  }
  if (kind === 6) {
    const value = parseIpv6(text.toLowerCase());
    return value === undefined ? undefined : { family: 6, value };
  }
  return undefined;
}

interface Cidr {
  family: 4 | 6;
  base: bigint;
  prefix: number;
}

function cidr(text: string): Cidr {
  const [addr, len] = text.split("/");
  const parsed = parseIpAddress(addr!);
  if (!parsed) throw new Error(`bad CIDR ${text}`);
  return { family: parsed.family, base: parsed.value, prefix: Number(len) };
}

function inCidr(ip: ParsedIp, net: Cidr): boolean {
  if (ip.family !== net.family) return false;
  const bits = BigInt(ip.family === 4 ? 32 : 128);
  const shift = bits - BigInt(net.prefix);
  return ip.value >> shift === net.base >> shift;
}

// Python ipaddress is_private ∪ is_loopback ∪ is_link_local ∪ is_reserved
// ∪ is_multicast ∪ is_unspecified for IPv4, plus CGNAT.
const BLOCKED_V4 = [
  "0.0.0.0/8",
  "10.0.0.0/8",
  "100.64.0.0/10", // CGNAT / Tailscale. Python's is_private misses it.
  "127.0.0.0/8",
  "169.254.0.0/16",
  "172.16.0.0/12",
  "192.0.0.0/24",
  "192.0.2.0/24",
  "192.168.0.0/16",
  "198.18.0.0/15",
  "198.51.100.0/24",
  "203.0.113.0/24",
  "224.0.0.0/4",
  "240.0.0.0/4", // reserved + 255.255.255.255 broadcast
].map(cidr);

const GLOBAL_UNICAST_V6 = cidr("2000::/3");
const BLOCKED_V6_WITHIN_GLOBAL = ["2001::/23", "2001:db8::/32"].map(cidr);
const MAPPED_V4 = cidr("::ffff:0:0/96");
const NAT64_V4 = cidr("64:ff9b::/96");
const SIX_TO_FOUR = cidr("2002::/16");

// The always-blocked floor: cloud metadata endpoints and link-local space.
const ALWAYS_BLOCKED_V4 = [
  "169.254.0.0/16", // AWS/GCP/Azure/DO/Oracle metadata, ECS task creds, Azure wire server
  "100.100.100.200/32", // Alibaba Cloud metadata
].map(cidr);
// IPv6 link-local (fe80::/10) is the v6 twin of 169.254/16: never a legit target.
const ALWAYS_BLOCKED_V6 = [cidr("fd00:ec2::254/128"), cidr("fe80::/10")];

export const ALWAYS_BLOCKED_HOSTNAMES: ReadonlySet<string> = new Set([
  "metadata.google.internal",
  "metadata.goog",
]);

/** Return the IPv4 embedded in mapped / NAT64 / 6to4 IPv6, if any. */
function embeddedIpv4(ip: ParsedIp): ParsedIp | undefined {
  if (ip.family !== 6) return undefined;
  if (inCidr(ip, MAPPED_V4) || inCidr(ip, NAT64_V4)) return { family: 4, value: ip.value & 0xffffffffn };
  if (inCidr(ip, SIX_TO_FOUR)) return { family: 4, value: (ip.value >> 80n) & 0xffffffffn };
  return undefined;
}

function toParsed(ip: string | ParsedIp): ParsedIp | undefined {
  return typeof ip === "string" ? parseIpAddress(ip) : ip;
}

/** True when the address is in the always-blocked floor (metadata / link-local). */
export function isAlwaysBlockedIp(address: string | ParsedIp): boolean {
  const ip = toParsed(address);
  if (!ip) return false;
  const v4 = ip.family === 4 ? ip : embeddedIpv4(ip);
  if (v4 && ALWAYS_BLOCKED_V4.some((net) => inCidr(v4, net))) return true;
  if (ip.family === 6) {
    if (ALWAYS_BLOCKED_V6.some((net) => inCidr(ip, net))) return true;
  }
  return false;
}

/** True when the address is private, loopback, link-local, reserved, multicast or unspecified. */
export function isBlockedIp(address: string | ParsedIp): boolean {
  const ip = toParsed(address);
  if (!ip) return true; // fail closed
  if (ip.family === 4) return BLOCKED_V4.some((net) => inCidr(ip, net));
  const v4 = embeddedIpv4(ip);
  if (v4) return BLOCKED_V4.some((net) => inCidr(v4, net));
  if (!inCidr(ip, GLOBAL_UNICAST_V6)) return true; // ::1, ::, fc00::/7, fe80::/10, ff00::/8, reserved
  return BLOCKED_V6_WITHIN_GLOBAL.some((net) => inCidr(ip, net));
}

// ---------------------------------------------------------------------------
// URL normalization
// ---------------------------------------------------------------------------

const SAFE_PATH = "/%:@!$&'()*+,;=";
const SAFE_QUERY = `${SAFE_PATH}?`;

function quote(text: string, safe: string): string {
  let out = "";
  for (const ch of text) {
    if (/[A-Za-z0-9_.~-]/.test(ch) || safe.includes(ch)) out += ch;
    else out += encodeURIComponent(ch).replace(/[!'()*]/g, (c) => `%${c.charCodeAt(0).toString(16).toUpperCase()}`);
  }
  return out;
}

/**
 * Return an ASCII-safe HTTP(S) URL. IDNA-encode the host and percent-encode
 * non-ASCII path/query/fragment text while preserving existing escapes and
 * reserved syntax. Non-HTTP input is returned trimmed and otherwise untouched.
 */
export function normalizeUrlForRequest(url: string): string {
  const raw = url.trim();
  const match = /^([A-Za-z][A-Za-z0-9+.-]*):\/\/([^/?#]*)([^?#]*)(?:\?([^#]*))?(?:#(.*))?$/s.exec(raw);
  if (!match) return raw;
  const [, scheme, authority, path = "", query, fragment] = match;
  if (!/^https?$/i.test(scheme!)) return raw;
  let netloc = authority!;
  const at = netloc.lastIndexOf("@");
  const userinfo = at >= 0 ? netloc.slice(0, at + 1) : "";
  let hostPort = at >= 0 ? netloc.slice(at + 1) : netloc;
  if (!hostPort.startsWith("[")) {
    const colon = hostPort.lastIndexOf(":");
    const host = colon >= 0 ? hostPort.slice(0, colon) : hostPort;
    const port = colon >= 0 ? hostPort.slice(colon) : "";
    // eslint-disable-next-line no-control-regex
    if (/[^\x00-\x7f]/.test(host)) {
      const ascii = domainToASCII(host);
      if (ascii) hostPort = `${ascii}${port}`;
    }
  }
  netloc = `${userinfo}${hostPort}`;
  let out = `${scheme}://${netloc}${quote(path, SAFE_PATH)}`;
  if (query !== undefined) out += `?${quote(query, SAFE_QUERY)}`;
  if (fragment !== undefined) out += `#${quote(fragment, SAFE_QUERY)}`;
  return out;
}

// ---------------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------------

function envAllowsPrivate(env: NodeJS.ProcessEnv): boolean {
  const value = (env.BEE_ALLOW_PRIVATE_URLS ?? "").trim().toLowerCase();
  return value === "true" || value === "1" || value === "yes";
}

interface ParsedTarget {
  scheme: string;
  hostname: string;
}

function parseTarget(url: string): ParsedTarget | UrlSafetyVerdict {
  let parsed: URL;
  try {
    parsed = new URL(url.trim());
  } catch {
    return block("invalid_url", `invalid URL: ${JSON.stringify(url)}`);
  }
  const scheme = parsed.protocol.replace(/:$/, "").toLowerCase();
  if (scheme !== "http" && scheme !== "https") {
    return block("unsupported_scheme", `unsupported URL scheme: ${scheme || "<empty>"}`);
  }
  // WHATWG URL canonicalizes 0x7f.1, 2130706433, 127.1 and similar forms to
  // dotted-quad, which defeats the classic integer/hex host bypasses.
  const hostname = parsed.hostname.toLowerCase().replace(/\.$/, "").replace(/^\[|\]$/g, "");
  if (!hostname) return block("missing_host", "URL has no hostname");
  return { scheme, hostname };
}

function block(reason: UrlSafetyReason, message: string, extra: Partial<UrlSafetyVerdict> = {}): UrlSafetyVerdict {
  return { safe: false, reason, message, addresses: [], ...extra };
}

async function resolveAll(
  hostname: string,
  resolver: HostResolver,
): Promise<{ ok: true; addresses: string[] } | { ok: false }> {
  if (parseIpAddress(hostname)) return { ok: true, addresses: [hostname] };
  try {
    const results = await resolver(hostname);
    if (results.length === 0) return { ok: false };
    return { ok: true, addresses: results.map((r) => r.address) };
  } catch {
    return { ok: false };
  }
}

/**
 * Full SSRF check with a structured verdict. Fails closed.
 */
export async function checkUrlSafety(url: string, options: UrlSafetyOptions = {}): Promise<UrlSafetyVerdict> {
  try {
    const target = parseTarget(url);
    if ("safe" in target) return target;
    const { scheme, hostname } = target;
    const blockedHosts = new Set([...ALWAYS_BLOCKED_HOSTNAMES, ...(options.extraBlockedHostnames ?? [])]);
    if (blockedHosts.has(hostname)) {
      return block("blocked_hostname", `blocked internal hostname: ${hostname}`, { hostname });
    }
    const allowAll = options.allowPrivate ?? envAllowsPrivate(options.env ?? process.env);
    const trusted = new Set([...(options.trustedPrivateHosts ?? [])].map((h) => h.toLowerCase()));
    const allowThisHost = scheme === "https" && trusted.has(hostname);

    const resolved = await resolveAll(hostname, options.resolver ?? defaultHostResolver);
    if (!resolved.ok) {
      return block("dns_failure", `DNS resolution failed for ${hostname}`, { hostname });
    }
    let usedPrivateAllowance = false;
    for (const address of resolved.addresses) {
      const ip = parseIpAddress(address);
      if (!ip) {
        return block("unparseable_address", `unparseable address ${JSON.stringify(address)} for ${hostname}`, {
          hostname,
          addresses: resolved.addresses,
          blockedAddress: address,
        });
      }
      if (isAlwaysBlockedIp(ip)) {
        return block("metadata_address", `blocked cloud metadata / link-local address: ${hostname} -> ${address}`, {
          hostname,
          addresses: resolved.addresses,
          blockedAddress: address,
        });
      }
      if (isBlockedIp(ip)) {
        if (allowAll || allowThisHost) {
          usedPrivateAllowance = true;
          continue;
        }
        return block("private_address", `blocked private/internal address: ${hostname} -> ${address}`, {
          hostname,
          addresses: resolved.addresses,
          blockedAddress: address,
        });
      }
    }
    return {
      safe: true,
      reason: "ok",
      message: "ok",
      hostname,
      addresses: resolved.addresses,
      ...(usedPrivateAllowance ? { privateAllowed: true } : {}),
    };
  } catch (error) {
    return block("check_error", `URL safety check error: ${error instanceof Error ? error.message : String(error)}`);
  }
}

export async function isSafeUrl(url: string, options: UrlSafetyOptions = {}): Promise<boolean> {
  return (await checkUrlSafety(url, options)).safe;
}

/**
 * The non-negotiable floor only: metadata hostnames/IPs and link-local
 * space. Parse errors and DNS failures return false, so the caller decides.
 */
export async function isAlwaysBlockedUrl(
  url: string,
  options: Pick<UrlSafetyOptions, "resolver" | "extraBlockedHostnames"> = {},
): Promise<boolean> {
  try {
    const target = parseTarget(url);
    if ("safe" in target) return false;
    const blockedHosts = new Set([...ALWAYS_BLOCKED_HOSTNAMES, ...(options.extraBlockedHostnames ?? [])]);
    if (blockedHosts.has(target.hostname)) return true;
    const resolved = await resolveAll(target.hostname, options.resolver ?? defaultHostResolver);
    if (!resolved.ok) return false;
    return resolved.addresses.some((a) => isAlwaysBlockedIp(a));
  } catch {
    return false;
  }
}

// ---------------------------------------------------------------------------
// Redirect-validating fetch
// ---------------------------------------------------------------------------

export class UnsafeUrlError extends Error {
  readonly verdict: UrlSafetyVerdict;
  readonly url: string;
  readonly hop: number;
  constructor(url: string, verdict: UrlSafetyVerdict, hop: number) {
    super(`refusing to fetch ${url}${hop > 0 ? ` (redirect hop ${hop})` : ""}: ${verdict.message}`);
    this.name = "UnsafeUrlError";
    this.verdict = verdict;
    this.url = url;
    this.hop = hop;
  }
}

export class RedirectPolicyError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "RedirectPolicyError";
  }
}

export interface SafeFetchOptions extends UrlSafetyOptions {
  fetch?: typeof fetch;
  /** Max redirect hops to follow (default 5). */
  maxRedirects?: number;
  /** Allow https → http redirects (default false). */
  allowDowngrade?: boolean;
  /** Normalize IRIs with `normalizeUrlForRequest` first (default true). */
  normalize?: boolean;
  /** Observe each hop's verdict, for audit logs. */
  onHop?: (event: { url: string; hop: number; verdict: UrlSafetyVerdict }) => void;
}

const REDIRECT_STATUSES = new Set([301, 302, 303, 307, 308]);
const CREDENTIAL_HEADERS = ["authorization", "cookie", "proxy-authorization"];

export type SafeFetch = (url: string, init?: RequestInit) => Promise<Response>;

/**
 * Wrap `fetch` so the initial URL and every redirect target pass
 * `checkUrlSafety`. Redirects are followed manually: 303 (and 301/302 for
 * non-GET/HEAD) become a bodyless GET, credentials are stripped on
 * cross-origin hops, and https→http downgrades are refused unless allowed.
 */
export function createSafeFetch(options: SafeFetchOptions = {}): SafeFetch {
  const doFetch = options.fetch ?? globalThis.fetch;
  const maxRedirects = options.maxRedirects ?? 5;
  return async (inputUrl, init = {}) => {
    let url = options.normalize === false ? inputUrl.trim() : normalizeUrlForRequest(inputUrl);
    let method = (init.method ?? "GET").toUpperCase();
    let body = init.body;
    const headers = new Headers(init.headers);
    for (let hop = 0; ; hop += 1) {
      const verdict = await checkUrlSafety(url, options);
      options.onHop?.({ url, hop, verdict });
      if (!verdict.safe) throw new UnsafeUrlError(url, verdict, hop);
      const response = await doFetch(url, { ...init, method, body, headers: new Headers(headers), redirect: "manual" });
      if (!REDIRECT_STATUSES.has(response.status)) return response;
      const location = response.headers.get("location");
      if (!location) return response;
      if (hop >= maxRedirects) throw new RedirectPolicyError(`too many redirects (>${maxRedirects}) starting at ${inputUrl}`);
      const next = new URL(location, url);
      const current = new URL(url);
      if (current.protocol === "https:" && next.protocol === "http:" && !options.allowDowngrade) {
        throw new RedirectPolicyError(`refusing https→http redirect downgrade to ${next.href}`);
      }
      if (next.origin !== current.origin) for (const h of CREDENTIAL_HEADERS) headers.delete(h);
      if (response.status === 303 || ((response.status === 301 || response.status === 302) && method !== "GET" && method !== "HEAD")) {
        method = method === "HEAD" ? "HEAD" : "GET";
        body = undefined;
        headers.delete("content-type");
        headers.delete("content-length");
      }
      // Release the redirect body so the connection can be reused.
      await response.body?.cancel().catch(() => undefined);
      url = next.href;
    }
  };
}

export interface SafeUrlFetcherOptions extends SafeFetchOptions {
  /** Cap on response text, in bytes (default 512 KiB). Excess is truncated. */
  maxBytes?: number;
}

/**
 * A text fetcher (for example `UrlFetcher` in context-references) that goes
 * through `createSafeFetch`. Non-2xx responses throw, and the body is
 * truncated at `maxBytes`.
 */
export function createSafeUrlFetcher(options: SafeUrlFetcherOptions = {}): (url: string) => Promise<string> {
  const safeFetch = createSafeFetch(options);
  const maxBytes = options.maxBytes ?? 512 * 1024;
  return async (url) => {
    const response = await safeFetch(url);
    if (!response.ok) throw new Error(`HTTP ${response.status} fetching ${url}`);
    if (!response.body) return "";
    const reader = response.body.getReader();
    const chunks: Uint8Array[] = [];
    let total = 0;
    let truncated = false;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      const room = maxBytes - total;
      if (value.byteLength > room) {
        chunks.push(value.subarray(0, room));
        total += room;
        truncated = true;
        await reader.cancel().catch(() => undefined);
        break;
      }
      chunks.push(value);
      total += value.byteLength;
    }
    const text = new TextDecoder("utf-8", { fatal: false }).decode(Buffer.concat(chunks));
    return truncated ? `${text}\n[truncated at ${maxBytes} bytes]` : text;
  };
}
