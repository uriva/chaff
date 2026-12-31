import { context, type Injection } from "@uri/inject";
import { nonempty } from "gamla";
import type { MediaAttachment } from "./agent.ts";
import { encodeBase64 } from "./runtime.ts";
import { baseMimeType } from "./utils.ts";

export const defaultMaxMediaBytes = 20 * 1024 * 1024;
export const maxGeminiMediaUploadBytes = 50 * 1024 * 1024;
export const defaultMaxMediaRedirects = 5;
export const defaultMediaFetchTimeoutMs = 30_000;

export const supportedMediaMimeTypes: ReadonlySet<string> = new Set([
  "image/jpeg",
  "image/jpg",
  "image/png",
  "image/gif",
  "image/webp",
  "image/x-icon",
  "image/vnd.microsoft.icon",
  "application/pdf",
  "video/mp4",
  "video/mpeg",
  "video/mov",
  "video/quicktime",
  "video/webm",
  "audio/mpeg",
  "audio/mp3",
  "audio/wav",
  "audio/x-wav",
  "audio/wave",
  "audio/ogg",
  "audio/opus",
  "application/ogg",
  "audio/webm",
  "audio/mp4",
  "audio/m4a",
  "audio/x-m4a",
  "audio/flac",
  "audio/x-flac",
  "audio/aac",
  "audio/x-aac",
]);

const genericBinaryMimeTypes: ReadonlySet<string> = new Set([
  "application/octet-stream",
  "binary/octet-stream",
]);

const redirectStatusCodes: ReadonlySet<number> = new Set([
  301,
  302,
  303,
  307,
  308,
]);

const textLikeAttachmentMimeTypes: ReadonlySet<string> = new Set([
  "application/json",
  "application/xml",
  "application/javascript",
  "application/x-javascript",
  "application/typescript",
  "application/x-typescript",
]);

const isTextLikeMime = (mimeType: string): boolean => {
  const normalized = baseMimeType(mimeType);
  return normalized.startsWith("text/") ||
    textLikeAttachmentMimeTypes.has(normalized);
};

export const invalidMediaUrlError = (url: string): string =>
  `Invalid media URL: ${url}`;

export const unsupportedMediaProtocolError = (protocol: string): string =>
  `Unsupported media URL protocol: ${protocol}`;

export const mediaUrlCredentialsError =
  "Media URL must not include embedded credentials";

export const blockedMediaHostError = (host: string): string =>
  `Blocked unsafe media host: ${host}`;

export const blockedMediaIpError = (host: string, ip: string): string =>
  `Blocked unsafe media IP address for ${host}: ${ip}`;

export const mediaUrlPolicyDeniedError = (url: string): string =>
  `Media URL denied by allowlist policy: ${url}`;

export const mediaDnsResolutionError = (host: string): string =>
  `Failed to resolve media host: ${host}`;

export const tooManyMediaRedirectsError = (maxRedirects: number): string =>
  `Too many redirects while fetching media (max ${maxRedirects})`;

export const missingRedirectLocationError =
  "Redirect response missing Location header";

export const invalidRedirectLocationError = (location: string): string =>
  `Invalid redirect Location: ${location}`;

export const mediaTooLargeError = (bytes: number, maxBytes: number): string =>
  `Media exceeds maximum allowed size (${bytes} bytes > ${maxBytes} bytes)`;

export const unsupportedMediaMimeError = (mimeType: string): string =>
  `Unsupported media MIME type: ${mimeType}`;

export const invalidMediaMagicBytesError = (mimeType: string): string =>
  `Fetched media does not match declared MIME type ${mimeType}`;

export const mediaTimeoutError = (url: string, timeoutMs: number): string =>
  `Failed to fetch media from ${url}: request timed out after ${timeoutMs}ms`;

export const mediaHttpStatusError = (status: number): string =>
  `Failed to fetch media: ${status}`;

export type MediaFetchErrorKind =
  | "invalid_url"
  | "blocked_host"
  | "policy_denied"
  | "dns_failed"
  | "redirect"
  | "timeout"
  | "http_status"
  | "oversized"
  | "invalid_mime"
  | "invalid_magic_bytes";

export type MediaFetchError = Error & {
  mediaFetchErrorKind: MediaFetchErrorKind;
};

const createMediaFetchError = (
  kind: MediaFetchErrorKind,
  message: string,
): MediaFetchError =>
  Object.assign(new Error(message), { mediaFetchErrorKind: kind });

const isObject = (x: unknown): x is Record<string, unknown> =>
  typeof x === "object" && x !== null;

export const isMediaFetchError = (
  error: unknown,
  kind?: MediaFetchErrorKind,
): error is MediaFetchError =>
  error instanceof Error &&
  "mediaFetchErrorKind" in error &&
  typeof error.mediaFetchErrorKind === "string" &&
  (kind === undefined || error.mediaFetchErrorKind === kind);

export type MediaUrlPolicy = (url: URL) => boolean;
export type MediaDnsResolver = (hostname: string) => Promise<string[]>;
export type MediaFetchFn = (
  input: string | URL | Request,
  init?: RequestInit,
) => Promise<Response>;

const allowLoopbackMediaFetchInjection: Injection<() => boolean> = context(
  (): boolean => false,
);
export const injectAllowLoopbackMediaFetch =
  allowLoopbackMediaFetchInjection.inject;
export const accessAllowLoopbackMediaFetch =
  allowLoopbackMediaFetchInjection.access;

const mediaUrlPolicyInjection: Injection<() => MediaUrlPolicy | undefined> =
  context((): MediaUrlPolicy | undefined => undefined);
export const injectMediaUrlPolicy = mediaUrlPolicyInjection.inject;
export const accessMediaUrlPolicy = mediaUrlPolicyInjection.access;

const defaultMediaFetch: MediaFetchFn = (input, init) =>
  globalThis.fetch(input, init);

const mediaFetchInjection: Injection<() => MediaFetchFn> = context(
  () => defaultMediaFetch,
);
export const injectMediaFetch = mediaFetchInjection.inject;
export const accessMediaFetch = mediaFetchInjection.access;

const getDenoResolveDns = ():
  | ((
    query: string,
    recordType: "A" | "AAAA",
  ) => Promise<string[]>)
  | undefined => {
  const g: unknown = globalThis;
  if (!isObject(g) || !isObject(g.Deno)) return undefined;
  const fn = g.Deno.resolveDns;
  return typeof fn === "function"
    ? (query, recordType) =>
      Promise.resolve(fn.call(g.Deno, query, recordType)).then((res) =>
        Array.isArray(res)
          ? res.filter((x): x is string => typeof x === "string")
          : []
      )
    : undefined;
};

const resolveWithDenoDns = async (
  resolveDns: (query: string, recordType: "A" | "AAAA") => Promise<string[]>,
  hostname: string,
): Promise<string[]> => {
  const results = await Promise.allSettled([
    resolveDns(hostname, "A"),
    resolveDns(hostname, "AAAA"),
  ]);
  return results.flatMap((r) => (r.status === "fulfilled" ? r.value : []));
};

const resolveWithNodeDns = async (hostname: string): Promise<string[]> => {
  const dns = await import("node:dns/promises").catch(() => undefined);
  if (!dns || typeof dns.lookup !== "function") {
    throw createMediaFetchError(
      "dns_failed",
      mediaDnsResolutionError(hostname),
    );
  }
  const records = await dns.lookup(hostname, { all: true, verbatim: true });
  return records.map((entry) => entry.address);
};

export const defaultMediaDnsResolver: MediaDnsResolver = async (
  hostname: string,
): Promise<string[]> => {
  const denoResolve = getDenoResolveDns();
  if (denoResolve) {
    return await resolveWithDenoDns(denoResolve, hostname);
  }
  return await resolveWithNodeDns(hostname);
};

const mediaDnsResolverInjection: Injection<() => MediaDnsResolver> = context(
  () => defaultMediaDnsResolver,
);
export const injectMediaDnsResolver = mediaDnsResolverInjection.inject;
export const accessMediaDnsResolver = mediaDnsResolverInjection.access;

const parseIpv4Part = (part: string): number | undefined => {
  if (!part) return undefined;
  if (/^0[xX][0-9a-fA-F]+$/.test(part)) {
    const val = Number.parseInt(part.slice(2), 16);
    return Number.isSafeInteger(val) && val >= 0 ? val : undefined;
  }
  if (/^0[0-7]+$/.test(part)) {
    const val = Number.parseInt(part, 8);
    return Number.isSafeInteger(val) && val >= 0 ? val : undefined;
  }
  if (/^(0|[1-9][0-9]*)$/.test(part)) {
    const val = Number.parseInt(part, 10);
    return Number.isSafeInteger(val) && val >= 0 ? val : undefined;
  }
  return undefined;
};

const normalizeHost = (raw: string): string =>
  raw.trim().replace(/^\[|\]$/g, "").replace(/\.+$/, "").toLowerCase();

export const parseIpv4ToUint32 = (host: string): number | undefined => {
  const clean = normalizeHost(host);
  if (!clean || clean.includes(":")) return undefined;
  const parts = clean.split(".");
  if (parts.length < 1 || parts.length > 4) return undefined;
  const nums = parts.map(parseIpv4Part);
  if (nums.some((n) => n === undefined)) return undefined;
  const values = nums.filter((n): n is number => n !== undefined);
  const last = values[values.length - 1];
  const leading = values.slice(0, -1);
  if (leading.some((n) => n > 0xff)) return undefined;
  const maxLast = 2 ** (8 * (5 - values.length)) - 1;
  if (last > maxLast) return undefined;
  const prefix = leading.reduce(
    (acc, n, i) => acc + n * (2 ** (8 * (3 - i))),
    0,
  );
  return (prefix + last) >>> 0;
};

const parseStrictDottedIpv4 = (host: string): number | undefined => {
  const parts = host.split(".");
  if (parts.length !== 4) return undefined;
  if (parts.some((p) => !/^(0|[1-9][0-9]*)$/.test(p))) return undefined;
  const nums = parts.map((p) => Number.parseInt(p, 10));
  if (nums.some((n) => n < 0 || n > 255)) return undefined;
  return (((nums[0] << 24) | (nums[1] << 16) | (nums[2] << 8) | nums[3]) >>>
    0);
};

const parseHexGroup = (group: string): number | undefined =>
  /^[0-9a-f]{1,4}$/.test(group) ? Number.parseInt(group, 16) : undefined;

const parseIpv6Section = (section: string): number[] | undefined => {
  if (!section) return [];
  const rawParts = section.split(":");
  const last = rawParts[rawParts.length - 1];
  if (last.includes(".")) {
    const ipv4 = parseStrictDottedIpv4(last);
    if (ipv4 === undefined) return undefined;
    const prefixGroups = rawParts.slice(0, -1).map(parseHexGroup);
    if (prefixGroups.some((g) => g === undefined)) return undefined;
    return [
      ...prefixGroups.filter((g): g is number => g !== undefined),
      (ipv4 >>> 16) & 0xffff,
      ipv4 & 0xffff,
    ];
  }
  const groups = rawParts.map(parseHexGroup);
  if (groups.some((g) => g === undefined)) return undefined;
  return groups.filter((g): g is number => g !== undefined);
};

export const parseIpv6ToGroups = (
  host: string,
): readonly number[] | undefined => {
  const clean = normalizeHost(host);
  if (!clean.includes(":") || clean.includes("%")) return undefined;
  const halves = clean.split("::");
  if (halves.length > 2) return undefined;
  if (halves.length === 1) {
    const groups = parseIpv6Section(halves[0]);
    return groups && groups.length === 8 ? groups : undefined;
  }
  const left = parseIpv6Section(halves[0]);
  const right = parseIpv6Section(halves[1]);
  if (!left || !right) return undefined;
  if (halves[0].includes(".")) return undefined;
  const missing = 8 - (left.length + right.length);
  if (missing < 1) return undefined;
  return [...left, ...Array<number>(missing).fill(0), ...right];
};

const isIpv4InCidr = (
  ip: number,
  base: number,
  prefixBits: number,
): boolean => {
  const mask = prefixBits === 0 ? 0 : (~0 << (32 - prefixBits)) >>> 0;
  return ((ip & mask) >>> 0) === ((base & mask) >>> 0);
};

const isLoopbackIpv4Int = (ip: number): boolean =>
  isIpv4InCidr(ip, 0x7f000000, 8);

const blockedIpv4Cidrs: ReadonlyArray<readonly [number, number]> = [
  [0x00000000, 8], // 0.0.0.0/8 unspecified
  [0x0a000000, 8], // 10.0.0.0/8 RFC1918
  [0x64400000, 10], // 100.64.0.0/10 CGNAT
  [0xa9fe0000, 16], // 169.254.0.0/16 link-local / cloud metadata
  [0xac100000, 12], // 172.16.0.0/12 RFC1918
  [0xc0000000, 24], // 192.0.0.0/24 IETF protocol assignments
  [0xc0000200, 24], // 192.0.2.0/24 TEST-NET-1
  [0xc0586300, 24], // 192.88.99.0/24 6to4 relay anycast
  [0xc0a80000, 16], // 192.168.0.0/16 RFC1918
  [0xc6120000, 15], // 198.18.0.0/15 benchmarking
  [0xc6336400, 24], // 198.51.100.0/24 TEST-NET-2
  [0xcb007100, 24], // 203.0.113.0/24 TEST-NET-3
  [0xe0000000, 4], // 224.0.0.0/4 multicast
  [0xf0000000, 4], // 240.0.0.0/4 reserved & broadcast
];

const isBlockedIpv4Int = (ip: number, allowLoopback: boolean): boolean => {
  if (isLoopbackIpv4Int(ip)) return !allowLoopback;
  return blockedIpv4Cidrs.some(([base, bits]) => isIpv4InCidr(ip, base, bits));
};

const isLoopbackIpv6Groups = (g: readonly number[]): boolean =>
  g[0] === 0 && g[1] === 0 && g[2] === 0 && g[3] === 0 &&
  g[4] === 0 && g[5] === 0 && g[6] === 0 && g[7] === 1;

const extractIpv4MappedIpv6 = (g: readonly number[]): number | undefined =>
  g[0] === 0 && g[1] === 0 && g[2] === 0 && g[3] === 0 &&
    g[4] === 0 && g[5] === 0xffff
    ? (((g[6] << 16) | g[7]) >>> 0)
    : undefined;

const isSpecialGlobalUnicastIpv6 = (g: readonly number[]): boolean =>
  (g[0] === 0x2001 && g[1] === 0x0000) || // 2001::/32 Teredo
  (g[0] === 0x2001 && g[1] === 0x0002 && g[2] === 0x0000) || // 2001:2::/48 benchmarking
  (g[0] === 0x2001 && (g[1] & 0xfff0) === 0x0010) || // 2001:10::/28 ORCHID
  (g[0] === 0x2001 && (g[1] & 0xfff0) === 0x0020) || // 2001:20::/28 ORCHIDv2
  (g[0] === 0x2001 && g[1] === 0x0db8) || // 2001:db8::/32 documentation
  g[0] === 0x2002 || // 2002::/16 6to4
  (g[0] === 0x3fff && (g[1] & 0xf000) === 0x0000); // 3fff::/20 documentation (RFC 9637)

const isBlockedIpv6Groups = (
  g: readonly number[],
  allowLoopback: boolean,
): boolean => {
  if (isLoopbackIpv6Groups(g)) return !allowLoopback;
  const mappedIpv4 = extractIpv4MappedIpv6(g);
  if (mappedIpv4 !== undefined) {
    return isBlockedIpv4Int(mappedIpv4, allowLoopback);
  }
  const isGlobalUnicast = (g[0] & 0xe000) === 0x2000;
  if (!isGlobalUnicast) return true;
  return isSpecialGlobalUnicastIpv6(g);
};

export const isBlockedIp = (
  ip: string,
  allowLoopback = false,
): boolean => {
  const clean = normalizeHost(ip);
  if (!clean || clean.includes("%")) return true;
  const ipv4 = parseIpv4ToUint32(clean);
  if (ipv4 !== undefined) return isBlockedIpv4Int(ipv4, allowLoopback);
  const ipv6 = parseIpv6ToGroups(clean);
  if (ipv6 !== undefined) return isBlockedIpv6Groups(ipv6, allowLoopback);
  return true;
};

const isLoopbackHostname = (host: string): boolean =>
  host === "localhost" ||
  host.endsWith(".localhost") ||
  host === "localhost.localdomain" ||
  host.endsWith(".localhost.localdomain");

const isAlwaysBlockedHostname = (host: string): boolean =>
  host === "metadata" ||
  host === "metadata.google.internal" ||
  host.endsWith(".local") ||
  host.endsWith(".internal");

export const isLoopbackHostOrIp = (host: string): boolean => {
  const clean = normalizeHost(host);
  if (isLoopbackHostname(clean)) return true;
  const ipv4 = parseIpv4ToUint32(clean);
  if (ipv4 !== undefined) return isLoopbackIpv4Int(ipv4);
  const ipv6 = parseIpv6ToGroups(clean);
  if (ipv6 !== undefined) {
    if (isLoopbackIpv6Groups(ipv6)) return true;
    const mapped = extractIpv4MappedIpv6(ipv6);
    return mapped !== undefined && isLoopbackIpv4Int(mapped);
  }
  return false;
};

const validateStaticHost = (
  rawHostname: string,
  allowLoopback: boolean,
): { host: string; literalIp: boolean } => {
  const clean = normalizeHost(rawHostname);
  if (!clean || clean.includes("%")) {
    throw createMediaFetchError(
      "blocked_host",
      blockedMediaHostError(rawHostname),
    );
  }
  if (isAlwaysBlockedHostname(clean)) {
    throw createMediaFetchError("blocked_host", blockedMediaHostError(clean));
  }
  if (isLoopbackHostname(clean)) {
    if (allowLoopback) return { host: clean, literalIp: true };
    throw createMediaFetchError("blocked_host", blockedMediaHostError(clean));
  }
  const ipv4 = parseIpv4ToUint32(clean);
  if (ipv4 !== undefined) {
    if (isBlockedIpv4Int(ipv4, allowLoopback)) {
      throw createMediaFetchError(
        "blocked_host",
        blockedMediaIpError(clean, clean),
      );
    }
    return { host: clean, literalIp: true };
  }
  const ipv6 = parseIpv6ToGroups(clean);
  if (ipv6 !== undefined) {
    if (isBlockedIpv6Groups(ipv6, allowLoopback)) {
      throw createMediaFetchError(
        "blocked_host",
        blockedMediaIpError(clean, clean),
      );
    }
    return { host: clean, literalIp: true };
  }
  if (rawHostname.includes("[") || rawHostname.includes(":")) {
    throw createMediaFetchError(
      "blocked_host",
      blockedMediaHostError(rawHostname),
    );
  }
  return { host: clean, literalIp: false };
};

const parseUrlOrThrow = (url: string): URL => {
  try {
    return new URL(url);
  } catch {
    throw createMediaFetchError("invalid_url", invalidMediaUrlError(url));
  }
};

const parseAndValidateUrlStructure = (
  url: string,
  allowedProtocols: readonly string[],
  allowLoopback: boolean,
): { parsed: URL; host: string; literalIp: boolean } => {
  const parsed = parseUrlOrThrow(url);
  if (!allowedProtocols.includes(parsed.protocol)) {
    throw createMediaFetchError(
      "invalid_url",
      unsupportedMediaProtocolError(parsed.protocol),
    );
  }
  if (parsed.username !== "" || parsed.password !== "") {
    throw createMediaFetchError("invalid_url", mediaUrlCredentialsError);
  }
  const policy = accessMediaUrlPolicy();
  if (policy && !policy(parsed)) {
    throw createMediaFetchError(
      "policy_denied",
      mediaUrlPolicyDeniedError(parsed.toString()),
    );
  }
  const { host, literalIp } = validateStaticHost(
    parsed.hostname,
    allowLoopback,
  );
  return { parsed, host, literalIp };
};

export const isSafePublicHttpsUrl = (url: string): boolean => {
  try {
    parseAndValidateUrlStructure(url, ["https:"], false);
    return true;
  } catch {
    return false;
  }
};

export const validateSafeMediaUrl = async (
  url: string,
  opts?: { allowedProtocols?: readonly string[] },
): Promise<URL> => {
  const allowedProtocols = opts?.allowedProtocols ?? ["http:", "https:"];
  const allowLoopback = accessAllowLoopbackMediaFetch();
  const { parsed, host, literalIp } = parseAndValidateUrlStructure(
    url,
    allowedProtocols,
    allowLoopback,
  );
  if (literalIp) return parsed;
  const resolvedIps = await accessMediaDnsResolver()(host).catch(() => {
    throw createMediaFetchError("dns_failed", mediaDnsResolutionError(host));
  });
  if (!nonempty(resolvedIps)) {
    throw createMediaFetchError("dns_failed", mediaDnsResolutionError(host));
  }
  // External domain names must never resolve to loopback even when loopback
  // override is enabled for literal localhost/127.0.0.1 test servers.
  const blocked = resolvedIps.find((ip) => isBlockedIp(ip, false));
  if (blocked !== undefined) {
    throw createMediaFetchError(
      "blocked_host",
      blockedMediaIpError(host, blocked),
    );
  }
  return parsed;
};

const hasBytesAt = (
  bytes: Uint8Array,
  offset: number,
  expected: readonly number[],
): boolean =>
  bytes.length >= offset + expected.length &&
  expected.every((b, i) => bytes[offset + i] === b);

const isPng = (bytes: Uint8Array): boolean =>
  hasBytesAt(bytes, 0, [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

const isJpeg = (bytes: Uint8Array): boolean =>
  hasBytesAt(bytes, 0, [0xff, 0xd8, 0xff]);

const isGif = (bytes: Uint8Array): boolean =>
  hasBytesAt(bytes, 0, [0x47, 0x49, 0x46, 0x38, 0x37, 0x61]) ||
  hasBytesAt(bytes, 0, [0x47, 0x49, 0x46, 0x38, 0x39, 0x61]);

const isWebp = (bytes: Uint8Array): boolean =>
  hasBytesAt(bytes, 0, [0x52, 0x49, 0x46, 0x46]) &&
  hasBytesAt(bytes, 8, [0x57, 0x45, 0x42, 0x50]);

const isIco = (bytes: Uint8Array): boolean =>
  hasBytesAt(bytes, 0, [0x00, 0x00, 0x01, 0x00]) ||
  hasBytesAt(bytes, 0, [0x00, 0x00, 0x02, 0x00]);

const isPdf = (bytes: Uint8Array): boolean =>
  hasBytesAt(bytes, 0, [0x25, 0x50, 0x44, 0x46, 0x2d]);

const isIsoBmff = (bytes: Uint8Array): boolean =>
  bytes.length >= 12 && hasBytesAt(bytes, 4, [0x66, 0x74, 0x79, 0x70]);

const quickTimeAtoms: ReadonlyArray<readonly number[]> = [
  [0x6d, 0x6f, 0x6f, 0x76], // moov
  [0x6d, 0x64, 0x61, 0x74], // mdat
  [0x77, 0x69, 0x64, 0x65], // wide
  [0x66, 0x72, 0x65, 0x65], // free
  [0x73, 0x6b, 0x69, 0x70], // skip
  [0x70, 0x6e, 0x6f, 0x74], // pnot
];

const isQuickTime = (bytes: Uint8Array): boolean =>
  isIsoBmff(bytes) ||
  (bytes.length >= 8 &&
    quickTimeAtoms.some((atom) => hasBytesAt(bytes, 4, atom)));

const isEbml = (bytes: Uint8Array): boolean =>
  hasBytesAt(bytes, 0, [0x1a, 0x45, 0xdf, 0xa3]);

const mpegTsSyncPeekBytes = 189;

const isMpegVideo = (bytes: Uint8Array): boolean =>
  hasBytesAt(bytes, 0, [0x00, 0x00, 0x01, 0xb3]) ||
  hasBytesAt(bytes, 0, [0x00, 0x00, 0x01, 0xba]) ||
  (bytes.length >= mpegTsSyncPeekBytes && bytes[0] === 0x47 &&
    bytes[188] === 0x47);

const isMp3 = (bytes: Uint8Array): boolean =>
  hasBytesAt(bytes, 0, [0x49, 0x44, 0x33]) ||
  (bytes.length >= 2 &&
    bytes[0] === 0xff &&
    (bytes[1] & 0xe0) === 0xe0 &&
    (bytes[1] & 0x18) !== 0x08 &&
    (bytes[1] & 0x06) !== 0x00);

const isWav = (bytes: Uint8Array): boolean =>
  hasBytesAt(bytes, 0, [0x52, 0x49, 0x46, 0x46]) &&
  hasBytesAt(bytes, 8, [0x57, 0x41, 0x56, 0x45]);

const isOgg = (bytes: Uint8Array): boolean =>
  hasBytesAt(bytes, 0, [0x4f, 0x67, 0x67, 0x53]);

const isFlac = (bytes: Uint8Array): boolean =>
  hasBytesAt(bytes, 0, [0x66, 0x4c, 0x61, 0x43]);

const isAac = (bytes: Uint8Array): boolean =>
  hasBytesAt(bytes, 0, [0x41, 0x44, 0x49, 0x46]) ||
  (bytes.length >= 2 && bytes[0] === 0xff && (bytes[1] & 0xf6) === 0xf0);

const mediaMagicValidators: Readonly<
  Record<string, (bytes: Uint8Array) => boolean>
> = {
  "image/png": isPng,
  "image/jpeg": isJpeg,
  "image/jpg": isJpeg,
  "image/gif": isGif,
  "image/webp": isWebp,
  "image/x-icon": isIco,
  "image/vnd.microsoft.icon": isIco,
  "application/pdf": isPdf,
  "video/mp4": isIsoBmff,
  "video/quicktime": isQuickTime,
  "video/mov": isQuickTime,
  "video/webm": isEbml,
  "video/mpeg": isMpegVideo,
  "audio/mpeg": isMp3,
  "audio/mp3": isMp3,
  "audio/wav": isWav,
  "audio/x-wav": isWav,
  "audio/wave": isWav,
  "audio/ogg": isOgg,
  "audio/opus": isOgg,
  "application/ogg": isOgg,
  "audio/webm": isEbml,
  "audio/mp4": isIsoBmff,
  "audio/m4a": isIsoBmff,
  "audio/x-m4a": isIsoBmff,
  "audio/flac": isFlac,
  "audio/x-flac": isFlac,
  "audio/aac": isAac,
  "audio/x-aac": isAac,
};

export const isValidMedia = (mimeType: string, bytes: Uint8Array): boolean => {
  const normalized = baseMimeType(mimeType);
  const validator = mediaMagicValidators[normalized];
  return validator ? validator(bytes) : false;
};

export const resolveValidatedMediaMimeType = (
  response: Response,
  declaredMimeType?: string,
): string => {
  const headerMime = baseMimeType(response.headers.get("content-type") ?? "");
  if (headerMime && !genericBinaryMimeTypes.has(headerMime)) {
    return headerMime;
  }
  const declared = baseMimeType(declaredMimeType ?? "");
  return declared || headerMime || "application/octet-stream";
};

const isTimeoutOrAbortError = (error: unknown): boolean =>
  error instanceof Error &&
  (error.name === "AbortError" || error.name === "TimeoutError");

const parseContentLength = (response: Response): number | undefined => {
  const raw = response.headers.get("content-length");
  if (!raw) return undefined;
  const n = Number(raw.trim());
  return Number.isFinite(n) && n >= 0 ? n : undefined;
};

const concatBytes = (
  chunks: Uint8Array[],
  totalBytes: number,
): Uint8Array<ArrayBuffer> => {
  const out = new Uint8Array(new ArrayBuffer(totalBytes));
  chunks.reduce((offset, chunk) => {
    out.set(chunk, offset);
    return offset + chunk.byteLength;
  }, 0);
  return out;
};

const readBoundedChunks = async (
  reader: ReadableStreamDefaultReader<Uint8Array>,
  maxBytes: number,
  chunks: Uint8Array[],
  totalBytes: number,
): Promise<Uint8Array<ArrayBuffer>> => {
  const { done, value } = await reader.read();
  if (done) return concatBytes(chunks, totalBytes);
  const nextTotal = totalBytes + value.byteLength;
  if (nextTotal > maxBytes) {
    await reader.cancel().catch(() => {});
    throw createMediaFetchError(
      "oversized",
      mediaTooLargeError(nextTotal, maxBytes),
    );
  }
  chunks.push(value);
  return readBoundedChunks(reader, maxBytes, chunks, nextTotal);
};

const readBoundedBytes = (
  body: ReadableStream<Uint8Array>,
  maxBytes: number,
): Promise<Uint8Array<ArrayBuffer>> =>
  readBoundedChunks(body.getReader(), maxBytes, [], 0);

const minMagicPeekBytes = 32;

const requiredMagicPeekBytes = (resolvedMime: string): number =>
  resolvedMime === "video/mpeg" ? mpegTsSyncPeekBytes : minMagicPeekBytes;

const peekInitialChunks = async (
  reader: ReadableStreamDefaultReader<Uint8Array>,
  maxBytes: number,
  minPeekBytes: number,
  chunks: Uint8Array[],
  totalBytes: number,
): Promise<{ chunks: Uint8Array[]; totalBytes: number; done: boolean }> => {
  if (totalBytes >= minPeekBytes) {
    return { chunks, totalBytes, done: false };
  }
  const { done, value } = await reader.read();
  if (done) return { chunks, totalBytes, done: true };
  const nextTotal = totalBytes + value.byteLength;
  if (nextTotal > maxBytes) {
    await reader.cancel().catch(() => {});
    throw createMediaFetchError(
      "oversized",
      mediaTooLargeError(nextTotal, maxBytes),
    );
  }
  chunks.push(value);
  return peekInitialChunks(reader, maxBytes, minPeekBytes, chunks, nextTotal);
};

const createBoundedReplayStream = (
  initialChunks: Uint8Array[],
  initialBytes: number,
  initialDone: boolean,
  reader: ReadableStreamDefaultReader<Uint8Array>,
  maxBytes: number,
  onFinished: () => void,
): ReadableStream<Uint8Array> => {
  const state = {
    pendingIndex: 0,
    totalBytes: initialBytes,
    done: initialDone,
  };
  return new ReadableStream<Uint8Array>({
    pull: async (controller) => {
      if (state.pendingIndex < initialChunks.length) {
        controller.enqueue(initialChunks[state.pendingIndex]);
        state.pendingIndex += 1;
        return;
      }
      if (state.done) {
        onFinished();
        controller.close();
        return;
      }
      try {
        const { done, value } = await reader.read();
        if (done) {
          state.done = true;
          onFinished();
          controller.close();
          return;
        }
        state.totalBytes += value.byteLength;
        if (state.totalBytes > maxBytes) {
          onFinished();
          await reader.cancel().catch(() => {});
          controller.error(
            createMediaFetchError(
              "oversized",
              mediaTooLargeError(state.totalBytes, maxBytes),
            ),
          );
          return;
        }
        controller.enqueue(value);
      } catch (error) {
        onFinished();
        controller.error(error);
      }
    },
    cancel: async (reason) => {
      onFinished();
      await reader.cancel(reason).catch(() => {});
    },
  });
};

export type SafeMediaFetchOptions = {
  allowedProtocols?: readonly string[];
  maxRedirects?: number;
  timeoutMs?: number;
};

const resolveRedirectUrl = (location: string, base: URL): string => {
  try {
    return new URL(location, base).toString();
  } catch {
    throw createMediaFetchError(
      "redirect",
      invalidRedirectLocationError(location),
    );
  }
};

const createTimeoutController = (
  url: string,
  timeoutMs: number,
): { signal: AbortSignal; clear: () => void } => {
  const controller = new AbortController();
  const timerId = setTimeout(
    () =>
      controller.abort(
        createMediaFetchError("timeout", mediaTimeoutError(url, timeoutMs)),
      ),
    timeoutMs,
  );
  return {
    signal: controller.signal,
    clear: () => clearTimeout(timerId),
  };
};

const fetchMediaHop = async (
  currentUrl: string,
  hopCount: number,
  maxRedirects: number,
  allowedProtocols: readonly string[],
  timeoutMs: number,
  signal: AbortSignal,
): Promise<{ response: Response; finalUrl: string }> => {
  const validated = await validateSafeMediaUrl(currentUrl, {
    allowedProtocols,
  });
  const response = await accessMediaFetch()(validated.toString(), {
    redirect: "manual",
    signal,
  }).catch((error: unknown) => {
    if (isMediaFetchError(error, "timeout")) throw error;
    if (isTimeoutOrAbortError(error)) {
      throw createMediaFetchError(
        "timeout",
        mediaTimeoutError(currentUrl, timeoutMs),
      );
    }
    throw error;
  });
  if (redirectStatusCodes.has(response.status)) {
    await response.body?.cancel().catch(() => {});
    if (hopCount >= maxRedirects) {
      throw createMediaFetchError(
        "redirect",
        tooManyMediaRedirectsError(maxRedirects),
      );
    }
    const location = response.headers.get("location");
    if (!location) {
      throw createMediaFetchError("redirect", missingRedirectLocationError);
    }
    const nextUrl = resolveRedirectUrl(location, validated);
    return fetchMediaHop(
      nextUrl,
      hopCount + 1,
      maxRedirects,
      allowedProtocols,
      timeoutMs,
      signal,
    );
  }
  return { response, finalUrl: validated.toString() };
};

const safeFetchMediaResponseWithTimeout = async (
  url: string,
  opts?: SafeMediaFetchOptions,
): Promise<
  { response: Response; finalUrl: string; clearTimeout: () => void }
> => {
  const allowedProtocols = opts?.allowedProtocols ?? ["http:", "https:"];
  const maxRedirects = opts?.maxRedirects ?? defaultMaxMediaRedirects;
  const timeoutMs = opts?.timeoutMs ?? defaultMediaFetchTimeoutMs;
  const timeout = createTimeoutController(url, timeoutMs);
  try {
    const result = await fetchMediaHop(
      url,
      0,
      maxRedirects,
      allowedProtocols,
      timeoutMs,
      timeout.signal,
    );
    return { ...result, clearTimeout: timeout.clear };
  } catch (error) {
    timeout.clear();
    throw error;
  }
};

export const safeFetchMediaResponse = async (
  url: string,
  opts?: SafeMediaFetchOptions,
): Promise<{ response: Response; finalUrl: string }> => {
  const { response, finalUrl, clearTimeout: clear } =
    await safeFetchMediaResponseWithTimeout(url, opts);
  clear();
  return { response, finalUrl };
};

export type SafeMediaBytesOptions = SafeMediaFetchOptions & {
  declaredMimeType?: string;
  maxBytes?: number;
  allowTextLike?: boolean;
  allowedMimeTypes?: ReadonlySet<string>;
};

const validateResolvedMime = (
  resolvedMime: string,
  allowTextLike: boolean,
  allowedMimeTypes?: ReadonlySet<string>,
): void => {
  if (allowTextLike) {
    if (!isTextLikeMime(resolvedMime)) {
      throw createMediaFetchError(
        "invalid_mime",
        unsupportedMediaMimeError(resolvedMime),
      );
    }
    return;
  }
  if (
    !supportedMediaMimeTypes.has(resolvedMime) ||
    (allowedMimeTypes && !allowedMimeTypes.has(resolvedMime))
  ) {
    throw createMediaFetchError(
      "invalid_mime",
      unsupportedMediaMimeError(resolvedMime),
    );
  }
};

const hasNulByte = (bytes: Uint8Array): boolean => bytes.includes(0);

const validatePayloadBytes = (
  resolvedMime: string,
  bytes: Uint8Array,
  allowTextLike: boolean,
): void => {
  if (allowTextLike && isTextLikeMime(resolvedMime)) {
    if (hasNulByte(bytes)) {
      throw createMediaFetchError(
        "invalid_magic_bytes",
        invalidMediaMagicBytesError(resolvedMime),
      );
    }
    return;
  }
  if (!isValidMedia(resolvedMime, bytes)) {
    throw createMediaFetchError(
      "invalid_magic_bytes",
      invalidMediaMagicBytesError(resolvedMime),
    );
  }
};

export const safeFetchMediaBytes = async (
  url: string,
  opts?: SafeMediaBytesOptions,
): Promise<
  { bytes: Uint8Array<ArrayBuffer>; mimeType: string; finalUrl: string }
> => {
  const maxBytes = opts?.maxBytes ?? defaultMaxMediaBytes;
  const allowTextLike = opts?.allowTextLike ?? false;
  const timeoutMs = opts?.timeoutMs ?? defaultMediaFetchTimeoutMs;
  const { response, finalUrl, clearTimeout: clear } =
    await safeFetchMediaResponseWithTimeout(url, opts);
  try {
    if (!response.ok) {
      await response.body?.cancel().catch(() => {});
      throw createMediaFetchError(
        "http_status",
        mediaHttpStatusError(response.status),
      );
    }
    const resolvedMime = resolveValidatedMediaMimeType(
      response,
      opts?.declaredMimeType,
    );
    try {
      validateResolvedMime(
        resolvedMime,
        allowTextLike,
        opts?.allowedMimeTypes,
      );
    } catch (error) {
      await response.body?.cancel().catch(() => {});
      throw error;
    }
    const contentLength = parseContentLength(response);
    if (contentLength !== undefined && contentLength > maxBytes) {
      await response.body?.cancel().catch(() => {});
      throw createMediaFetchError(
        "oversized",
        mediaTooLargeError(contentLength, maxBytes),
      );
    }
    const bytes = response.body
      ? await readBoundedBytes(response.body, maxBytes).catch(
        (error: unknown) => {
          if (isMediaFetchError(error, "timeout")) throw error;
          if (isTimeoutOrAbortError(error)) {
            throw createMediaFetchError(
              "timeout",
              mediaTimeoutError(url, timeoutMs),
            );
          }
          throw error;
        },
      )
      : new Uint8Array(new ArrayBuffer(0));
    validatePayloadBytes(resolvedMime, bytes, allowTextLike);
    return { bytes, mimeType: resolvedMime, finalUrl };
  } finally {
    clear();
  }
};

export const safeFetchMediaStream = async (
  url: string,
  opts?: SafeMediaBytesOptions,
): Promise<{
  stream: ReadableStream<Uint8Array>;
  mimeType: string;
  finalUrl: string;
}> => {
  const maxBytes = opts?.maxBytes ?? maxGeminiMediaUploadBytes;
  const allowTextLike = opts?.allowTextLike ?? false;
  const timeoutMs = opts?.timeoutMs ?? defaultMediaFetchTimeoutMs;
  const { response, finalUrl, clearTimeout: clear } =
    await safeFetchMediaResponseWithTimeout(url, opts);
  if (!response.ok || !response.body) {
    clear();
    await response.body?.cancel().catch(() => {});
    throw createMediaFetchError(
      "http_status",
      mediaHttpStatusError(response.status),
    );
  }
  const resolvedMime = resolveValidatedMediaMimeType(
    response,
    opts?.declaredMimeType,
  );
  try {
    validateResolvedMime(resolvedMime, allowTextLike, opts?.allowedMimeTypes);
  } catch (error) {
    clear();
    await response.body.cancel().catch(() => {});
    throw error;
  }
  const contentLength = parseContentLength(response);
  if (contentLength !== undefined && contentLength > maxBytes) {
    clear();
    await response.body.cancel().catch(() => {});
    throw createMediaFetchError(
      "oversized",
      mediaTooLargeError(contentLength, maxBytes),
    );
  }
  const reader = response.body.getReader();
  const peeked = await peekInitialChunks(
    reader,
    maxBytes,
    requiredMagicPeekBytes(resolvedMime),
    [],
    0,
  ).catch(
    (error: unknown) => {
      clear();
      if (isMediaFetchError(error, "timeout")) throw error;
      if (isTimeoutOrAbortError(error)) {
        throw createMediaFetchError(
          "timeout",
          mediaTimeoutError(url, timeoutMs),
        );
      }
      throw error;
    },
  );
  const initialBytes = concatBytes(peeked.chunks, peeked.totalBytes);
  try {
    validatePayloadBytes(resolvedMime, initialBytes, allowTextLike);
  } catch (error) {
    clear();
    await reader.cancel().catch(() => {});
    throw error;
  }
  if (peeked.done) clear();
  const stream = createBoundedReplayStream(
    peeked.chunks,
    peeked.totalBytes,
    peeked.done,
    reader,
    maxBytes,
    clear,
  );
  return { stream, mimeType: resolvedMime, finalUrl };
};

export type SafeAttachmentFetchResult =
  | { kind: "ok"; base64: string; mimeType: string }
  | { kind: "oversized" }
  | { kind: "error"; error: unknown };

export const safeFetchAttachmentBase64 = async (
  attachment: MediaAttachment,
  opts?: {
    maxBytes?: number;
    allowTextLike?: boolean;
    allowedMimeTypes?: ReadonlySet<string>;
    timeoutMs?: number;
  },
): Promise<SafeAttachmentFetchResult> => {
  if (attachment.kind !== "file" || !attachment.fileUri) {
    return { kind: "error", error: new Error("Missing file attachment URI") };
  }
  try {
    const { bytes, mimeType } = await safeFetchMediaBytes(attachment.fileUri, {
      declaredMimeType: attachment.mimeType,
      maxBytes: opts?.maxBytes ?? defaultMaxMediaBytes,
      allowTextLike: opts?.allowTextLike ?? false,
      allowedMimeTypes: opts?.allowedMimeTypes,
      timeoutMs: opts?.timeoutMs,
    });
    return { kind: "ok", base64: encodeBase64(bytes), mimeType };
  } catch (error) {
    if (isMediaFetchError(error, "oversized")) {
      return { kind: "oversized" };
    }
    console.error("Error fetching file attachment:", error);
    return { kind: "error", error };
  }
};
