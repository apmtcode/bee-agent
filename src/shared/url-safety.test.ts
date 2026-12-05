import { describe, expect, it, vi } from "vitest";
import {
  checkUrlSafety,
  createSafeFetch,
  createSafeUrlFetcher,
  isAlwaysBlockedUrl,
  isBlockedIp,
  isSafeUrl,
  normalizeUrlForRequest,
  parseIpAddress,
  RedirectPolicyError,
  UnsafeUrlError,
  type HostResolver,
} from "./url-safety.js";

const resolveTo =
  (...addresses: string[]): HostResolver =>
  async () =>
    addresses.map((address) => ({ address, family: address.includes(":") ? 6 : 4 }));
const failingResolver: HostResolver = async () => {
  throw Object.assign(new Error("ENOTFOUND"), { code: "ENOTFOUND" });
};
const env = {}; // hermetic: ignore the real BEE_ALLOW_PRIVATE_URLS

describe("normalizeUrlForRequest", () => {
  it("percent-encodes non-ASCII paths and preserves existing escapes", () => {
    expect(normalizeUrlForRequest("https://wttr.in/Köln")).toBe("https://wttr.in/K%C3%B6ln");
    expect(normalizeUrlForRequest("https://wttr.in/K%C3%B6ln")).toBe("https://wttr.in/K%C3%B6ln");
  });
  it("preserves reserved query syntax", () => {
    expect(normalizeUrlForRequest("https://example.com/search?q=Köln&lang=de")).toBe(
      "https://example.com/search?q=K%C3%B6ln&lang=de",
    );
  });
  it("IDNA-encodes the hostname, keeping port and userinfo", () => {
    expect(normalizeUrlForRequest("https://münich.example/Köln")).toBe("https://xn--mnich-kva.example/K%C3%B6ln");
    expect(normalizeUrlForRequest("https://u:p@münich.example:8443/x")).toBe("https://u:p@xn--mnich-kva.example:8443/x");
  });
  it("leaves non-http input untouched", () => {
    expect(normalizeUrlForRequest("  ftp://x/Köln ")).toBe("ftp://x/Köln");
    expect(normalizeUrlForRequest("not a url")).toBe("not a url");
  });
});

describe("isBlockedIp", () => {
  it.each([
    "127.0.0.1", "10.0.0.1", "172.16.0.1", "192.168.1.1", "169.254.169.254", "0.0.0.0",
    "224.0.0.1", "255.255.255.255", "100.64.0.1", "100.100.100.100", "100.127.255.254",
    "198.18.0.23", "::1", "::", "fe80::1", "fc00::1", "fd12::1", "ff02::1",
    "::ffff:127.0.0.1", "::ffff:169.254.169.254", "fe80::1%eth0",
    // NAT64 / 6to4 wrapping private IPv4: global per Python ipaddress, blocked here.
    "64:ff9b::7f00:1", "64:ff9b::10.0.0.1", "2002:7f00:1::", "2001:db8::1",
  ])("blocks %s", (ip) => expect(isBlockedIp(ip)).toBe(true));

  it.each(["8.8.8.8", "93.184.216.34", "1.1.1.1", "100.0.0.1", "2606:4700::1", "2001:4860:4860::8888", "64:ff9b::808:808", "2002:808:808::"])(
    "allows %s",
    (ip) => expect(isBlockedIp(ip)).toBe(false),
  );

  it("fails closed on garbage", () => {
    expect(isBlockedIp("not-an-ip")).toBe(true);
    expect(parseIpAddress("1.2.3")).toBeUndefined();
    expect(parseIpAddress("[::1]")?.value).toBe(1n);
  });
});

describe("checkUrlSafety", () => {
  it("allows public hosts and reports resolved addresses", async () => {
    const verdict = await checkUrlSafety("https://example.com/image.png", { resolver: resolveTo("93.184.216.34"), env });
    expect(verdict).toMatchObject({ safe: true, reason: "ok", hostname: "example.com", addresses: ["93.184.216.34"] });
  });

  it("blocks bad schemes, missing scheme/host and empty input without DNS", async () => {
    const resolver = vi.fn(resolveTo("93.184.216.34"));
    expect((await checkUrlSafety("ftp://example.com/f", { resolver, env })).reason).toBe("unsupported_scheme");
    expect((await checkUrlSafety("file:///etc/passwd", { resolver, env })).reason).toBe("unsupported_scheme");
    expect((await checkUrlSafety("example.com/path", { resolver, env })).safe).toBe(false);
    expect((await checkUrlSafety("", { resolver, env })).reason).toBe("invalid_url");
    expect((await checkUrlSafety("http://", { resolver, env })).safe).toBe(false);
    expect(resolver).not.toHaveBeenCalled();
  });

  it("blocks private resolutions, checking every answer", async () => {
    const verdict = await checkUrlSafety("http://dual.example/", { resolver: resolveTo("93.184.216.34", "10.0.0.5"), env });
    expect(verdict).toMatchObject({ safe: false, reason: "private_address", blockedAddress: "10.0.0.5" });
  });

  it("canonicalizes integer/hex/short IPv4 hosts before classification", async () => {
    for (const url of ["http://2130706433/", "http://0x7f.1/", "http://127.1/", "http://[::ffff:127.0.0.1]/", "http://LOCALHOST./"]) {
      const verdict = await checkUrlSafety(url, { resolver: resolveTo("127.0.0.1"), env });
      expect(verdict.safe, url).toBe(false);
    }
  });

  it("literal IPs skip the resolver", async () => {
    const resolver = vi.fn(failingResolver);
    expect((await checkUrlSafety("http://[::1]:8080/", { resolver, env })).reason).toBe("private_address");
    expect((await checkUrlSafety("http://8.8.8.8/", { resolver, env })).safe).toBe(true);
    expect(resolver).not.toHaveBeenCalled();
  });

  it("fails closed on DNS failure, empty answers and unparseable addresses", async () => {
    expect((await checkUrlSafety("https://nx.example/", { resolver: failingResolver, env })).reason).toBe("dns_failure");
    expect((await checkUrlSafety("https://nx.example/", { resolver: resolveTo(), env })).reason).toBe("dns_failure");
    expect((await checkUrlSafety("https://x.invalid/", { resolver: resolveTo("not-an-ip%garbage"), env })).reason).toBe(
      "unparseable_address",
    );
  });

  it("strips IPv6 scope ids from resolved addresses", async () => {
    expect((await checkUrlSafety("http://h.example/", { resolver: resolveTo("::1%lo"), env })).safe).toBe(false);
    expect((await checkUrlSafety("http://h.example/", { resolver: resolveTo("fe80::1%eth0"), env })).reason).toBe(
      "metadata_address",
    );
  });

  it("always blocks metadata hostnames and IPs, even with allowPrivate", async () => {
    for (const url of ["http://metadata.google.internal/computeMetadata/v1/", "http://metadata.goog/", "http://METADATA.GOOGLE.INTERNAL./"]) {
      expect((await checkUrlSafety(url, { allowPrivate: true, resolver: resolveTo("8.8.8.8") })).reason).toBe("blocked_hostname");
    }
    for (const ip of ["169.254.169.254", "169.254.170.2", "100.100.100.200", "fd00:ec2::254", "::ffff:169.254.169.254"]) {
      const verdict = await checkUrlSafety("http://rebind.example/", { allowPrivate: true, resolver: resolveTo(ip) });
      expect(verdict.reason, ip).toBe("metadata_address");
    }
  });

  it("allowPrivate (option or env) lifts private blocking and flags it", async () => {
    const resolver = resolveTo("192.168.1.10");
    expect((await checkUrlSafety("http://nas.local/", { resolver, env })).safe).toBe(false);
    expect(await checkUrlSafety("http://nas.local/", { resolver, allowPrivate: true })).toMatchObject({ safe: true, privateAllowed: true });
    expect((await checkUrlSafety("http://nas.local/", { resolver, env: { BEE_ALLOW_PRIVATE_URLS: "yes" } })).safe).toBe(true);
    expect((await checkUrlSafety("http://nas.local/", { resolver, env: { BEE_ALLOW_PRIVATE_URLS: "no" } })).safe).toBe(false);
  });

  it("trusted private hosts need https and an exact match", async () => {
    const opts = { resolver: resolveTo("198.18.0.23"), trustedPrivateHosts: ["cdn.example.cn"], env };
    expect((await checkUrlSafety("https://cdn.example.cn/x", opts)).safe).toBe(true);
    expect((await checkUrlSafety("http://cdn.example.cn/x", opts)).safe).toBe(false);
    expect((await checkUrlSafety("https://sub.cdn.example.cn/x", opts)).safe).toBe(false);
    expect((await checkUrlSafety("https://cdn.example.cn/x", { ...opts, resolver: failingResolver })).safe).toBe(false);
  });

  it("extra blocked hostnames and resolver exceptions", async () => {
    expect((await checkUrlSafety("https://intranet.corp/", { extraBlockedHostnames: ["intranet.corp"], resolver: resolveTo("8.8.8.8"), env })).reason).toBe(
      "blocked_hostname",
    );
    expect(await isSafeUrl("https://ok.example/", { resolver: resolveTo("1.1.1.1"), env })).toBe(true);
  });
});

describe("isAlwaysBlockedUrl", () => {
  it("only fires on the metadata floor", async () => {
    expect(await isAlwaysBlockedUrl("http://169.254.169.254/latest/")).toBe(true);
    expect(await isAlwaysBlockedUrl("http://metadata.google.internal/")).toBe(true);
    expect(await isAlwaysBlockedUrl("http://evil.example/", { resolver: resolveTo("169.254.170.2") })).toBe(true);
    expect(await isAlwaysBlockedUrl("http://127.0.0.1/")).toBe(false);
    expect(await isAlwaysBlockedUrl("http://nx.example/", { resolver: failingResolver })).toBe(false);
    expect(await isAlwaysBlockedUrl("garbage")).toBe(false);
  });
});

function fakeFetch(routes: Record<string, () => Response>) {
  const calls: Array<{ url: string; init: RequestInit }> = [];
  const fn = (async (url: string, init: RequestInit) => {
    calls.push({ url, init });
    const route = routes[url];
    if (!route) throw new Error(`unexpected fetch ${url}`);
    return route();
  }) as unknown as typeof fetch;
  return { fn, calls };
}
const redirect = (status: number, location: string) => () => new Response(null, { status, headers: { location } });
const publicResolver: HostResolver = async (host) =>
  [{ address: host.startsWith("internal") ? "10.0.0.1" : "93.184.216.34", family: 4 }];

describe("createSafeFetch", () => {
  it("re-validates each redirect hop and blocks a redirect into private space", async () => {
    const { fn, calls } = fakeFetch({
      "https://a.example/start": redirect(302, "https://b.example/next"),
      "https://b.example/next": redirect(301, "http://169.254.169.254/latest/meta-data/"),
    });
    const hops: number[] = [];
    const safeFetch = createSafeFetch({ fetch: fn, resolver: publicResolver, env, allowDowngrade: true, onHop: (e) => hops.push(e.hop) });
    const error = await safeFetch("https://a.example/start").catch((e: unknown) => e);
    expect(error).toBeInstanceOf(UnsafeUrlError);
    expect((error as UnsafeUrlError).hop).toBe(2);
    expect((error as UnsafeUrlError).verdict.reason).toBe("metadata_address");
    expect(calls.map((c) => c.url)).toEqual(["https://a.example/start", "https://b.example/next"]);
    expect(calls.every((c) => c.init.redirect === "manual")).toBe(true);
    expect(hops).toEqual([0, 1, 2]);
  });

  it("blocks the initial URL without fetching", async () => {
    const { fn, calls } = fakeFetch({});
    await expect(createSafeFetch({ fetch: fn, resolver: publicResolver, env })("http://internal.svc/")).rejects.toBeInstanceOf(UnsafeUrlError);
    expect(calls).toHaveLength(0);
  });

  it("follows relative redirects, strips credentials cross-origin and rewrites 303 to GET", async () => {
    const { fn, calls } = fakeFetch({
      "https://a.example/form": redirect(303, "/done"),
      "https://a.example/done": redirect(307, "https://c.example/final"),
      "https://c.example/final": () => new Response("hello", { status: 200 }),
    });
    const res = await createSafeFetch({ fetch: fn, resolver: publicResolver, env })("https://a.example/form", {
      method: "POST",
      body: "x=1",
      headers: { authorization: "Bearer t", "content-type": "application/x-www-form-urlencoded" },
    });
    expect(await res.text()).toBe("hello");
    expect(calls[1]!.init.method).toBe("GET");
    expect(calls[1]!.init.body).toBeUndefined();
    expect(new Headers(calls[1]!.init.headers).get("authorization")).toBe("Bearer t"); // same origin
    expect(new Headers(calls[2]!.init.headers).get("authorization")).toBeNull(); // cross origin
  });

  it("refuses https→http downgrades and redirect loops", async () => {
    const down = fakeFetch({ "https://a.example/": redirect(302, "http://a.example/") });
    await expect(createSafeFetch({ fetch: down.fn, resolver: publicResolver, env })("https://a.example/")).rejects.toBeInstanceOf(
      RedirectPolicyError,
    );
    const loop = fakeFetch({ "https://a.example/l": redirect(302, "https://a.example/l") });
    await expect(createSafeFetch({ fetch: loop.fn, resolver: publicResolver, env, maxRedirects: 3 })("https://a.example/l")).rejects.toThrow(
      /too many redirects/,
    );
    expect(loop.calls).toHaveLength(4);
  });

  it("normalizes IRIs before checking and fetching", async () => {
    const { fn, calls } = fakeFetch({ "https://wttr.in/K%C3%B6ln": () => new Response("ok") });
    await createSafeFetch({ fetch: fn, resolver: publicResolver, env })("https://wttr.in/Köln");
    expect(calls[0]!.url).toBe("https://wttr.in/K%C3%B6ln");
  });
});

describe("createSafeUrlFetcher", () => {
  it("returns text, truncates at maxBytes and throws on non-2xx", async () => {
    const { fn } = fakeFetch({
      "https://a.example/big": () => new Response("x".repeat(100)),
      "https://a.example/exact": () => new Response("y".repeat(10)),
      "https://a.example/404": () => new Response("nope", { status: 404 }),
    });
    const fetcher = createSafeUrlFetcher({ fetch: fn, resolver: publicResolver, env, maxBytes: 10 });
    expect(await fetcher("https://a.example/big")).toBe(`${"x".repeat(10)}\n[truncated at 10 bytes]`);
    expect(await fetcher("https://a.example/exact")).toBe("y".repeat(10));
    await expect(fetcher("https://a.example/404")).rejects.toThrow(/HTTP 404/);
    await expect(fetcher("http://internal.svc/")).rejects.toBeInstanceOf(UnsafeUrlError);
  });
});
