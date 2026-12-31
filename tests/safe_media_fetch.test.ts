import { assert, assertEquals, assertRejects } from "@std/assert";
import { pipe } from "gamla";
import {
  defaultMaxMediaRedirects,
  injectAllowLoopbackMediaFetch,
  injectInspectMediaEnabled,
  injectMediaDnsResolver,
  injectMediaFetch,
  injectMediaUrlPolicy,
  inspectMediaUrlTool,
  inspectMediaUrlToolName,
  isMediaFetchError,
  isSafePublicHttpsUrl,
  isValidMedia,
  runAgent,
  safeFetchMediaBytes,
  safeFetchMediaStream,
  validateSafeMediaUrl,
} from "../mod.ts";
import {
  type HistoryEvent,
  injectAccessHistory,
  injectCallModel,
  injectOutputEvent,
  injectToolNotFound,
  ownUtteranceTurn,
  participantUtteranceTurn,
  toolUseTurn,
} from "../src/agent.ts";
import { attachmentsToContentBlocks } from "../src/anthropicAgent.ts";
import { attachmentsToDeepSeekParts } from "../src/deepseekJson.ts";
import {
  ensureGeminiAttachmentIsLink,
  injectRawUploadBlobToGemini,
} from "../src/gemini.ts";
import { attachmentsToContentParts } from "../src/kimiAgent.ts";
import { attachmentsToMetaParts } from "../src/metaJson.ts";
import { attachmentsToOpenRouterParts } from "../src/openrouterJson.ts";
import {
  blockedMediaHostError,
  blockedMediaIpError,
  invalidMediaMagicBytesError,
  isBlockedIp,
  mediaDnsResolutionError,
  mediaTooLargeError,
  mediaUrlCredentialsError,
  mediaUrlPolicyDeniedError,
  missingRedirectLocationError,
  parseIpv4ToUint32,
  parseIpv6ToGroups,
  tooManyMediaRedirectsError,
  unsupportedMediaMimeError,
  unsupportedMediaProtocolError,
} from "../src/safeMediaFetch.ts";
import { isRetryableUploadError } from "../src/utils.ts";

const validPng = new Uint8Array([
  0x89,
  0x50,
  0x4e,
  0x47,
  0x0d,
  0x0a,
  0x1a,
  0x0a,
  0x00,
  0x00,
  0x00,
  0x0d,
  0x49,
  0x48,
  0x44,
  0x52,
]);

const validJpeg = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10]);
const validGif89 = new Uint8Array([0x47, 0x49, 0x46, 0x38, 0x39, 0x61]);
const validGif87 = new Uint8Array([0x47, 0x49, 0x46, 0x38, 0x37, 0x61]);
const validWebp = new Uint8Array([
  0x52,
  0x49,
  0x46,
  0x46,
  0x24,
  0x00,
  0x00,
  0x00,
  0x57,
  0x45,
  0x42,
  0x50,
]);
const validIco = new Uint8Array([0x00, 0x00, 0x01, 0x00, 0x01, 0x00]);
const validPdf = new TextEncoder().encode("%PDF-1.7\n1 0 obj\n");
const validMp4 = new Uint8Array([
  0x00,
  0x00,
  0x00,
  0x18,
  0x66,
  0x74,
  0x79,
  0x70,
  0x69,
  0x73,
  0x6f,
  0x6d,
]);
const validMov = new Uint8Array([
  0x00,
  0x00,
  0x00,
  0x14,
  0x6d,
  0x6f,
  0x6f,
  0x76,
]);
const validWebm = new Uint8Array([0x1a, 0x45, 0xdf, 0xa3, 0x9f, 0x42]);
const validMpegPs = new Uint8Array([0x00, 0x00, 0x01, 0xba, 0x44, 0x00]);
const validMpegTs = Uint8Array.from(
  { length: 376 },
  (_, i) => (i === 0 || i === 188 ? 0x47 : 0),
);
const asciiStartingWithG = new TextEncoder().encode(
  "GET /latest/meta-data/iam/security-credentials/ HTTP/1.1\r\n" +
    "Host: 169.254.169.254\r\n".repeat(20),
);
const validMp3Id3 = new Uint8Array([0x49, 0x44, 0x33, 0x03, 0x00, 0x00]);
const validMp3Frame = new Uint8Array([0xff, 0xfb, 0x90, 0x00]);
const validWav = new Uint8Array([
  0x52,
  0x49,
  0x46,
  0x46,
  0x24,
  0x00,
  0x00,
  0x00,
  0x57,
  0x41,
  0x56,
  0x45,
]);
const validOgg = new Uint8Array([0x4f, 0x67, 0x67, 0x53, 0x00, 0x02]);
const validFlac = new Uint8Array([0x66, 0x4c, 0x61, 0x43, 0x00, 0x00]);
const validAac = new Uint8Array([0xff, 0xf1, 0x50, 0x80]);

const htmlPayload = new TextEncoder().encode(
  "<html><body><script>alert(1)</script></body></html>",
);
const svgPayload = new TextEncoder().encode(
  '<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>',
);

const publicDns = () => Promise.resolve(["93.184.216.34"]);

const drainReader = async (
  reader: ReadableStreamDefaultReader<Uint8Array>,
): Promise<void> => {
  const { done } = await reader.read();
  if (done) return;
  return drainReader(reader);
};

const makeChunkedStream = (
  chunks: Uint8Array[],
  onCancel?: () => void,
): ReadableStream<Uint8Array> => {
  const state = { index: 0 };
  return new ReadableStream<Uint8Array>({
    pull: (controller) => {
      if (state.index < chunks.length) {
        controller.enqueue(chunks[state.index]);
        state.index += 1;
        return;
      }
      controller.close();
    },
    cancel: () => {
      onCancel?.();
    },
  });
};

Deno.test("IP parser and isBlockedIp block private, loopback, metadata, CGNAT, reserved, and IPv4-mapped IPv6 addresses", () => {
  assertEquals(parseIpv4ToUint32("127.0.0.1"), 0x7f000001);
  assertEquals(parseIpv4ToUint32("127.1"), 0x7f000001);
  assertEquals(parseIpv4ToUint32("0177.0.0.1"), 0x7f000001);
  assertEquals(parseIpv4ToUint32("0x7f000001"), 0x7f000001);
  assertEquals(parseIpv4ToUint32("2130706433"), 0x7f000001);
  assertEquals(parseIpv4ToUint32("0251.0376.0251.0376"), 0xa9fea9fe);
  assertEquals(parseIpv4ToUint32("2852039166"), 0xa9fea9fe);
  assertEquals(parseIpv4ToUint32("example.com"), undefined);

  assertEquals(parseIpv6ToGroups("::1"), [0, 0, 0, 0, 0, 0, 0, 1]);
  assertEquals(
    parseIpv6ToGroups("::ffff:127.0.0.1"),
    [0, 0, 0, 0, 0, 0xffff, 0x7f00, 0x0001],
  );
  assertEquals(
    parseIpv6ToGroups("[::ffff:7f00:1]"),
    [0, 0, 0, 0, 0, 0xffff, 0x7f00, 0x0001],
  );
  assertEquals(parseIpv6ToGroups("fe80::1%eth0"), undefined);

  const blockedIps = [
    "0.0.0.0",
    "0.1.2.3",
    "10.0.0.1",
    "10.255.255.254",
    "100.64.0.1",
    "100.127.255.254",
    "127.0.0.1",
    "127.255.255.254",
    "127.1",
    "0177.0.0.1",
    "0x7f000001",
    "2130706433",
    "169.254.169.254",
    "169.254.0.1",
    "172.16.0.1",
    "172.31.255.255",
    "192.0.0.1",
    "192.0.2.1",
    "192.88.99.1",
    "192.168.0.1",
    "192.168.255.254",
    "198.18.0.1",
    "198.19.255.254",
    "198.51.100.1",
    "203.0.113.1",
    "224.0.0.1",
    "240.0.0.1",
    "255.255.255.255",
    "::",
    "::1",
    "::ffff:127.0.0.1",
    "::ffff:7f00:1",
    "::ffff:169.254.169.254",
    "::ffff:a9fe:a9fe",
    "::ffff:10.0.0.1",
    "::127.0.0.1",
    "64:ff9b::169.254.169.254",
    "64:ff9b::7f00:1",
    "fc00::1",
    "fd12:3456:789a::1",
    "fe80::1",
    "fe80::1%eth0",
    "ff02::1",
    "2001:db8::1",
    "2001::1",
    "2002:7f00:1::1",
  ];
  blockedIps.forEach((ip) =>
    assert(isBlockedIp(ip, false), `Expected IP to be blocked: ${ip}`)
  );

  const publicIps = [
    "1.1.1.1",
    "8.8.8.8",
    "93.184.216.34",
    "100.63.255.255",
    "100.128.0.1",
    "172.15.255.255",
    "172.32.0.1",
    "198.17.255.255",
    "198.20.0.1",
    "2606:2800:220:1:248:1893:25c8:1946",
    "2001:4860:4860::8888",
    "::ffff:93.184.216.34",
    "::ffff:5db8:d822",
  ];
  publicIps.forEach((ip) =>
    assert(!isBlockedIp(ip, false), `Expected public IP to be allowed: ${ip}`)
  );

  assert(!isBlockedIp("127.0.0.1", true));
  assert(!isBlockedIp("::1", true));
  assert(!isBlockedIp("::ffff:127.0.0.1", true));
  assert(isBlockedIp("169.254.169.254", true));
  assert(isBlockedIp("10.0.0.1", true));
  assert(isBlockedIp("fc00::1", true));
});

Deno.test("validateSafeMediaUrl and isSafePublicHttpsUrl block unsafe schemes, credentials, local hosts, and private DNS records", async () => {
  await assertRejects(
    () => validateSafeMediaUrl("file:///etc/passwd"),
    Error,
    unsupportedMediaProtocolError("file:"),
  );
  await assertRejects(
    () => validateSafeMediaUrl("ftp://cdn.example.com/pic.png"),
    Error,
    unsupportedMediaProtocolError("ftp:"),
  );
  await assertRejects(
    () => validateSafeMediaUrl("https://user:secret@93.184.216.34/pic.png"),
    Error,
    mediaUrlCredentialsError,
  );
  await assertRejects(
    () => validateSafeMediaUrl("http://localhost./pic.png"),
    Error,
    blockedMediaHostError("localhost"),
  );
  await assertRejects(
    () => validateSafeMediaUrl("http://metadata.google.internal/v1/"),
    Error,
    blockedMediaHostError("metadata.google.internal"),
  );
  await assertRejects(
    () => validateSafeMediaUrl("http://0177.0.0.1/pic.png"),
    Error,
    blockedMediaIpError("127.0.0.1", "127.0.0.1"),
  );
  await assertRejects(
    () => validateSafeMediaUrl("http://[::ffff:169.254.169.254]/latest"),
    Error,
    blockedMediaIpError("::ffff:a9fe:a9fe", "::ffff:a9fe:a9fe"),
  );

  // DNS rebinding to private IPv4
  await assertRejects(
    () =>
      injectMediaDnsResolver(() => () => Promise.resolve(["10.0.0.5"]))(() =>
        validateSafeMediaUrl("https://rebind.example.com/a.png")
      )(),
    Error,
    blockedMediaIpError("rebind.example.com", "10.0.0.5"),
  );

  // Multi-record DNS where one record is public and one is private -> blocked
  await assertRejects(
    () =>
      injectMediaDnsResolver(() => () =>
        Promise.resolve(["93.184.216.34", "192.168.1.9"])
      )(() => validateSafeMediaUrl("https://dual.example.com/a.png"))(),
    Error,
    blockedMediaIpError("dual.example.com", "192.168.1.9"),
  );

  // DNS resolution failure fails closed
  await assertRejects(
    () =>
      injectMediaDnsResolver(() => () => Promise.reject(new Error("NXDOMAIN")))(
        () => validateSafeMediaUrl("https://missing.example.invalid/a.png"),
      )(),
    Error,
    mediaDnsResolutionError("missing.example.invalid"),
  );

  // DNS empty result fails closed
  await assertRejects(
    () =>
      injectMediaDnsResolver(() => () => Promise.resolve([]))(() =>
        validateSafeMediaUrl("https://empty.example.invalid/a.png")
      )(),
    Error,
    mediaDnsResolutionError("empty.example.invalid"),
  );

  // Public DNS succeeds
  const okUrl = await injectMediaDnsResolver(() => publicDns)(() =>
    validateSafeMediaUrl("https://cdn.example.com/photo.png")
  )();
  assertEquals(okUrl.href, "https://cdn.example.com/photo.png");

  // Synchronous public HTTPS URL check for external URL pass-through
  assert(isSafePublicHttpsUrl("https://cdn.example.com/photo.png"));
  assert(isSafePublicHttpsUrl("https://93.184.216.34/photo.png"));
  assert(!isSafePublicHttpsUrl("http://cdn.example.com/photo.png"));
  assert(!isSafePublicHttpsUrl("https://localhost/photo.png"));
  assert(!isSafePublicHttpsUrl("https://127.0.0.2/photo.png"));
  assert(!isSafePublicHttpsUrl("https://169.254.169.254/latest/meta-data/"));
  assert(!isSafePublicHttpsUrl("https://[::1]/photo.png"));
  assert(!isSafePublicHttpsUrl("https://[::ffff:127.0.0.1]/photo.png"));
  assert(!isSafePublicHttpsUrl("https://10.0.0.1/photo.png"));
  assert(!isSafePublicHttpsUrl("https://user:pass@cdn.example.com/photo.png"));
});

Deno.test("safeFetchMediaBytes validates redirects manually on every hop and enforces redirect cap", async () => {
  // Redirect to cloud metadata IP is blocked before second fetch
  const seenUrls1: string[] = [];
  await assertRejects(
    () =>
      pipe(
        injectMediaDnsResolver(() => publicDns),
        injectMediaFetch(() => (input) => {
          seenUrls1.push(String(input));
          return Promise.resolve(
            new Response(null, {
              status: 302,
              headers: {
                location: "http://169.254.169.254/latest/meta-data/",
              },
            }),
          );
        }),
      )(() => safeFetchMediaBytes("https://cdn.example.com/start.png"))(),
    Error,
    blockedMediaIpError("169.254.169.254", "169.254.169.254"),
  );
  assertEquals(seenUrls1, ["https://cdn.example.com/start.png"]);

  // Redirect to hostname whose DNS resolves to private IP is blocked
  const seenUrls2: string[] = [];
  await assertRejects(
    () =>
      pipe(
        injectMediaDnsResolver(() => (host) =>
          Promise.resolve(
            host === "evil-hop.example.com" ? ["10.1.2.3"] : ["93.184.216.34"],
          )
        ),
        injectMediaFetch(() => (input) => {
          seenUrls2.push(String(input));
          return Promise.resolve(
            new Response(null, {
              status: 307,
              headers: { location: "https://evil-hop.example.com/secret.png" },
            }),
          );
        }),
      )(() => safeFetchMediaBytes("https://cdn.example.com/start.png"))(),
    Error,
    blockedMediaIpError("evil-hop.example.com", "10.1.2.3"),
  );
  assertEquals(seenUrls2, ["https://cdn.example.com/start.png"]);

  // Relative redirect to public path succeeds
  const seenUrls3: string[] = [];
  const redirected = await pipe(
    injectMediaDnsResolver(() => publicDns),
    injectMediaFetch(() => (input, init) => {
      assertEquals(init?.redirect, "manual");
      const url = String(input);
      seenUrls3.push(url);
      if (url.endsWith("/start.png")) {
        return Promise.resolve(
          new Response(null, {
            status: 302,
            headers: { location: "/assets/final.png" },
          }),
        );
      }
      return Promise.resolve(
        new Response(validPng, {
          status: 200,
          headers: { "content-type": "image/png" },
        }),
      );
    }),
  )(() => safeFetchMediaBytes("https://cdn.example.com/start.png"))();
  assertEquals(seenUrls3, [
    "https://cdn.example.com/start.png",
    "https://cdn.example.com/assets/final.png",
  ]);
  assertEquals(redirected.mimeType, "image/png");
  assertEquals(redirected.bytes, validPng);

  // Redirect loop exceeds maxRedirects
  await assertRejects(
    () =>
      pipe(
        injectMediaDnsResolver(() => publicDns),
        injectMediaFetch(() => () =>
          Promise.resolve(
            new Response(null, {
              status: 302,
              headers: { location: "https://cdn.example.com/loop.png" },
            }),
          )
        ),
      )(() => safeFetchMediaBytes("https://cdn.example.com/loop.png"))(),
    Error,
    tooManyMediaRedirectsError(defaultMaxMediaRedirects),
  );

  // Redirect missing Location header
  await assertRejects(
    () =>
      pipe(
        injectMediaDnsResolver(() => publicDns),
        injectMediaFetch(() => () =>
          Promise.resolve(new Response(null, { status: 302 }))
        ),
      )(() => safeFetchMediaBytes("https://cdn.example.com/no-loc.png"))(),
    Error,
    missingRedirectLocationError,
  );
});

Deno.test("safeFetchMediaBytes and safeFetchMediaStream enforce Content-Length and streaming byte-size caps", async () => {
  // Upfront Content-Length cap cancels stream without reading chunks
  const cancelState1 = { cancelled: false };
  const err1 = await assertRejects(
    () =>
      pipe(
        injectMediaDnsResolver(() => publicDns),
        injectMediaFetch(() => () =>
          Promise.resolve(
            new Response(
              makeChunkedStream([validPng], () => {
                cancelState1.cancelled = true;
              }),
              {
                status: 200,
                headers: {
                  "content-type": "image/png",
                  "content-length": "5000",
                },
              },
            ),
          )
        ),
      )(() =>
        safeFetchMediaBytes("https://cdn.example.com/huge.png", {
          maxBytes: 1024,
        })
      )(),
    Error,
    mediaTooLargeError(5000, 1024),
  );
  assert(isMediaFetchError(err1, "oversized"));
  assert(cancelState1.cancelled);

  // Streaming chunked overflow (no Content-Length) cancels reader immediately
  const cancelState2 = { cancelled: false };
  const chunkA = new Uint8Array(600);
  chunkA.set(validPng, 0);
  const chunkB = new Uint8Array(600);
  const chunkC = new Uint8Array(600);
  const err2 = await assertRejects(
    () =>
      pipe(
        injectMediaDnsResolver(() => publicDns),
        injectMediaFetch(() => () =>
          Promise.resolve(
            new Response(
              makeChunkedStream([chunkA, chunkB, chunkC], () => {
                cancelState2.cancelled = true;
              }),
              {
                status: 200,
                headers: { "content-type": "image/png" },
              },
            ),
          )
        ),
      )(() =>
        safeFetchMediaBytes("https://cdn.example.com/chunked.png", {
          maxBytes: 1000,
        })
      )(),
    Error,
    mediaTooLargeError(1200, 1000),
  );
  assert(isMediaFetchError(err2, "oversized"));
  assert(cancelState2.cancelled);

  // Streaming safeFetchMediaStream enforces mid-stream overflow without calling arrayBuffer/blob
  const cancelState3 = { cancelled: false };
  const { stream } = await pipe(
    injectMediaDnsResolver(() => publicDns),
    injectMediaFetch(() => () => {
      const res = new Response(
        makeChunkedStream(
          [
            validPng,
            new Uint8Array(200),
            new Uint8Array(900),
            new Uint8Array(900),
          ],
          () => {
            cancelState3.cancelled = true;
          },
        ),
        {
          status: 200,
          headers: { "content-type": "image/png" },
        },
      );
      res.arrayBuffer = () =>
        Promise.reject(new Error("must not call arrayBuffer"));
      res.blob = () => Promise.reject(new Error("must not call blob"));
      return Promise.resolve(res);
    }),
  )(() =>
    safeFetchMediaStream("https://cdn.example.com/stream.png", {
      maxBytes: 1000,
    })
  )();

  await assertRejects(
    () => drainReader(stream.getReader()),
    Error,
    mediaTooLargeError(1116, 1000),
  );
  assert(cancelState3.cancelled);
});

Deno.test("isValidMedia enforces strict MIME allowlist and magic bytes and rejects disguised HTML/SVG/text", async () => {
  const validCases: ReadonlyArray<readonly [string, Uint8Array]> = [
    ["image/png", validPng],
    ["image/png; charset=binary", validPng],
    ["image/jpeg", validJpeg],
    ["image/jpg", validJpeg],
    ["image/gif", validGif89],
    ["image/gif", validGif87],
    ["image/webp", validWebp],
    ["image/x-icon", validIco],
    ["application/pdf", validPdf],
    ["video/mp4", validMp4],
    ["video/quicktime", validMov],
    ["video/webm", validWebm],
    ["video/mpeg", validMpegPs],
    ["video/mpeg", validMpegTs],
    ["audio/mpeg", validMp3Id3],
    ["audio/mp3", validMp3Frame],
    ["audio/wav", validWav],
    ["audio/ogg", validOgg],
    ["audio/flac", validFlac],
    ["audio/aac", validAac],
  ];
  validCases.forEach(([mime, bytes]) =>
    assert(isValidMedia(mime, bytes), `Expected valid media for ${mime}`)
  );

  // Forged / mismatched / disallowed MIME types
  assert(!isValidMedia("image/png", htmlPayload));
  assert(!isValidMedia("image/png", svgPayload));
  assert(!isValidMedia("image/jpeg", htmlPayload));
  assert(!isValidMedia("image/webp", validWav));
  assert(!isValidMedia("application/pdf", htmlPayload));
  assert(!isValidMedia("image/png", new Uint8Array(0)));
  assert(!isValidMedia("text/html", htmlPayload));
  assert(!isValidMedia("image/svg+xml", svgPayload));
  assert(!isValidMedia("application/json", new TextEncoder().encode("{}")));
  assert(!isValidMedia("text/plain", new TextEncoder().encode("hello")));
  assert(!isValidMedia("application/octet-stream", validPng));
  assert(
    !isValidMedia(
      "video/mpeg",
      new TextEncoder().encode("GET /latest/meta-data/ HTTP/1.1"),
    ),
  );
  assert(!isValidMedia("video/mpeg", asciiStartingWithG));

  // Streaming video/mpeg rejects ASCII text starting with 'G' (0x47) and accepts valid MPEG-TS
  await assertRejects(
    () =>
      pipe(
        injectMediaDnsResolver(() => publicDns),
        injectMediaFetch(() => () =>
          Promise.resolve(
            new Response(asciiStartingWithG, {
              status: 200,
              headers: { "content-type": "video/mpeg" },
            }),
          )
        ),
      )(() => safeFetchMediaStream("https://cdn.example.com/evil.mpg"))(),
    Error,
    invalidMediaMagicBytesError("video/mpeg"),
  );
  const tsStreamRes = await pipe(
    injectMediaDnsResolver(() => publicDns),
    injectMediaFetch(() => () =>
      Promise.resolve(
        new Response(validMpegTs, {
          status: 200,
          headers: { "content-type": "video/mpeg" },
        }),
      )
    ),
  )(() => safeFetchMediaStream("https://cdn.example.com/valid.ts"))();
  assertEquals(tsStreamRes.mimeType, "video/mpeg");
  await drainReader(tsStreamRes.stream.getReader());

  // Server returning text/html overrides declared image/png and is rejected
  await assertRejects(
    () =>
      pipe(
        injectMediaDnsResolver(() => publicDns),
        injectMediaFetch(() => () =>
          Promise.resolve(
            new Response(htmlPayload, {
              status: 200,
              headers: { "content-type": "text/html; charset=utf-8" },
            }),
          )
        ),
      )(() =>
        safeFetchMediaBytes("https://cdn.example.com/fake.png", {
          declaredMimeType: "image/png",
        })
      )(),
    Error,
    unsupportedMediaMimeError("text/html"),
  );

  // Server returning image/png with HTML bytes fails magic-byte verification
  await assertRejects(
    () =>
      pipe(
        injectMediaDnsResolver(() => publicDns),
        injectMediaFetch(() => () =>
          Promise.resolve(
            new Response(htmlPayload, {
              status: 200,
              headers: { "content-type": "image/png" },
            }),
          )
        ),
      )(() => safeFetchMediaBytes("https://cdn.example.com/forged.png"))(),
    Error,
    invalidMediaMagicBytesError("image/png"),
  );

  // Server returning image/svg+xml is rejected by MIME allowlist
  await assertRejects(
    () =>
      pipe(
        injectMediaDnsResolver(() => publicDns),
        injectMediaFetch(() => () =>
          Promise.resolve(
            new Response(svgPayload, {
              status: 200,
              headers: { "content-type": "image/svg+xml" },
            }),
          )
        ),
      )(() => safeFetchMediaBytes("https://cdn.example.com/vector.svg"))(),
    Error,
    unsupportedMediaMimeError("image/svg+xml"),
  );

  // Generic application/octet-stream with valid declared image/png and PNG magic bytes succeeds
  const octetRes = await pipe(
    injectMediaDnsResolver(() => publicDns),
    injectMediaFetch(() => () =>
      Promise.resolve(
        new Response(validPng, {
          status: 200,
          headers: { "content-type": "application/octet-stream" },
        }),
      )
    ),
  )(() =>
    safeFetchMediaBytes("https://cdn.example.com/raw", {
      declaredMimeType: "image/png",
    })
  )();
  assertEquals(octetRes.mimeType, "image/png");
  assertEquals(octetRes.bytes, validPng);
});

Deno.test("test-only loopback override allows loopback server while still blocking non-loopback private IPs", async () => {
  const ac = new AbortController();
  const server = Deno.serve(
    { port: 0, hostname: "127.0.0.1", signal: ac.signal, onListen: () => {} },
    () =>
      new Response(validPng, {
        status: 200,
        headers: { "content-type": "image/png" },
      }),
  );
  const url = `http://127.0.0.1:${server.addr.port}/ok.png`;

  try {
    // Blocked by default
    await assertRejects(
      () => safeFetchMediaBytes(url),
      Error,
      blockedMediaIpError("127.0.0.1", "127.0.0.1"),
    );

    // Allowed with explicit loopback override
    const fetched = await injectAllowLoopbackMediaFetch(() => true)(() =>
      safeFetchMediaBytes(url)
    )();
    assertEquals(fetched.mimeType, "image/png");
    assertEquals(fetched.bytes, validPng);

    // Cloud metadata, RFC1918, and external DNS rebinding to 127.0.0.1 remain blocked even with loopback override
    await assertRejects(
      () =>
        injectAllowLoopbackMediaFetch(() => true)(() =>
          validateSafeMediaUrl("http://169.254.169.254/latest/meta-data/")
        )(),
      Error,
      blockedMediaIpError("169.254.169.254", "169.254.169.254"),
    );
    await assertRejects(
      () =>
        pipe(
          injectAllowLoopbackMediaFetch(() => true),
          injectMediaDnsResolver(() => () => Promise.resolve(["127.0.0.1"])),
        )(() => validateSafeMediaUrl("https://rebind.example.com/pic.png"))(),
      Error,
      blockedMediaIpError("rebind.example.com", "127.0.0.1"),
    );
  } finally {
    ac.abort();
    await server.finished;
  }
});

Deno.test("injectMediaUrlPolicy and injectInspectMediaEnabled gate inspect_media_url", async () => {
  const policy = (u: URL) => u.hostname === "allowed.example.com";

  // Policy blocks disallowed URL directly and across redirects
  await assertRejects(
    () =>
      pipe(
        injectMediaDnsResolver(() => publicDns),
        injectMediaUrlPolicy(() => policy),
      )(() => validateSafeMediaUrl("https://other.example.com/a.png"))(),
    Error,
    mediaUrlPolicyDeniedError("https://other.example.com/a.png"),
  );

  // inspect_media_url tool returns policy denial and SSRF errors cleanly as tool strings
  const ssrfToolResult = await injectAccessHistory(() => Promise.resolve([]))(
    () =>
      inspectMediaUrlTool.handler(
        { url: "http://169.254.169.254/latest/meta-data/" },
        "call-ssrf",
      ),
  )();
  assert(
    typeof ssrfToolResult === "string" &&
      ssrfToolResult.includes(
        blockedMediaIpError("169.254.169.254", "169.254.169.254"),
      ),
  );

  const validToolResult = await pipe(
    injectAccessHistory(() => Promise.resolve([])),
    injectMediaDnsResolver(() => publicDns),
    injectMediaUrlPolicy(() => policy),
    injectMediaFetch(() => () =>
      Promise.resolve(
        new Response(validPng, {
          status: 200,
          headers: { "content-type": "image/png" },
        }),
      )
    ),
  )(() =>
    inspectMediaUrlTool.handler(
      { url: "https://allowed.example.com/photo.png" },
      "call-valid",
    )
  )();
  assert(
    typeof validToolResult === "object" &&
      validToolResult.attachments?.[0]?.kind === "inline" &&
      validToolResult.attachments[0].mimeType === "image/png",
  );

  // injectInspectMediaEnabled(() => false) omits inspect_media_url from runAgent builtin tools
  const missingTools: string[] = [];
  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "User", text: "Hello" }),
  ];
  const counter = { iter: 0 };
  await pipe(
    injectAccessHistory(() => Promise.resolve(history)),
    injectOutputEvent((event) => {
      history.push(event);
      return Promise.resolve();
    }),
    injectInspectMediaEnabled(() => false),
    injectToolNotFound((toolName) => {
      missingTools.push(toolName);
    }),
    injectCallModel(() => {
      counter.iter += 1;
      return Promise.resolve(
        counter.iter === 1
          ? [
            toolUseTurn({
              name: inspectMediaUrlToolName,
              args: { url: "https://allowed.example.com/photo.png" },
            }),
          ]
          : [ownUtteranceTurn("Done.")],
      );
    }),
  )(() =>
    runAgent({
      prompt: "Reply briefly.",
      tools: [],
      maxIterations: 3,
      timezoneIANA: "UTC",
    })
  )();
  assertEquals(missingTools, [inspectMediaUrlToolName]);
});

Deno.test("provider attachment fetchers (Gemini, Anthropic, Kimi, DeepSeek, Meta, OpenRouter) enforce SSRF and MIME validation", async () => {
  const fetchCalls: string[] = [];
  const spyFetch = (input: string | URL | Request): Promise<Response> => {
    const url = String(input);
    fetchCalls.push(url);
    if (url.endsWith("/forged.png")) {
      return Promise.resolve(
        new Response(htmlPayload, {
          status: 200,
          headers: { "content-type": "image/png" },
        }),
      );
    }
    if (url.endsWith("/mismatch-pdf.png")) {
      return Promise.resolve(
        new Response(validPdf, {
          status: 200,
          headers: { "content-type": "application/pdf" },
        }),
      );
    }
    if (url.endsWith("/actual-jpeg.png")) {
      return Promise.resolve(
        new Response(validJpeg, {
          status: 200,
          headers: { "content-type": "image/jpeg" },
        }),
      );
    }
    if (url.endsWith("/oversized.png")) {
      return Promise.resolve(
        new Response(validPng, {
          status: 200,
          headers: {
            "content-type": "image/png",
            "content-length": String(25 * 1024 * 1024),
          },
        }),
      );
    }
    return Promise.resolve(
      new Response(validPng, {
        status: 200,
        headers: { "content-type": "image/png" },
      }),
    );
  };

  // Gemini blocks SSRF and forged HTML-as-PNG before upload, and streams valid PNG
  const geminiUploads: string[] = [];
  const geminiSsrfErr = await assertRejects(
    () =>
      pipe(
        injectMediaDnsResolver(() => publicDns),
        injectMediaFetch(() => spyFetch),
        injectRawUploadBlobToGemini(() => (_src, mime) => {
          geminiUploads.push(mime);
          return Promise.resolve({
            geminiUri:
              "https://generativelanguage.googleapis.com/v1beta/files/ok",
            mimeType: mime,
          });
        }),
      )(() =>
        ensureGeminiAttachmentIsLink({
          kind: "file",
          mimeType: "image/png",
          fileUri: "http://169.254.169.254/latest/meta-data/",
        })
      )(),
    Error,
    blockedMediaIpError("169.254.169.254", "169.254.169.254"),
  );
  assert(!isRetryableUploadError(geminiSsrfErr));
  assertEquals(fetchCalls.length, 0);
  assertEquals(geminiUploads.length, 0);

  await assertRejects(
    () =>
      pipe(
        injectMediaDnsResolver(() => publicDns),
        injectMediaFetch(() => spyFetch),
        injectRawUploadBlobToGemini(() => (_src, mime) => {
          geminiUploads.push(mime);
          return Promise.resolve({
            geminiUri:
              "https://generativelanguage.googleapis.com/v1beta/files/bad",
            mimeType: mime,
          });
        }),
      )(() =>
        ensureGeminiAttachmentIsLink({
          kind: "file",
          mimeType: "image/png",
          fileUri: "https://cdn.example.com/forged.png",
        })
      )(),
    Error,
    invalidMediaMagicBytesError("image/png"),
  );
  assertEquals(geminiUploads.length, 0);

  // Gemini streams valid public PNG without calling arrayBuffer/blob
  const uploadedSources: boolean[] = [];
  const uploaded = await pipe(
    injectMediaDnsResolver(() => publicDns),
    injectMediaFetch(() => () => {
      const res = new Response(validPng, {
        status: 200,
        headers: { "content-type": "image/png" },
      });
      res.arrayBuffer = () =>
        Promise.reject(new Error("must not call arrayBuffer"));
      res.blob = () => Promise.reject(new Error("must not call blob"));
      return Promise.resolve(res);
    }),
    injectRawUploadBlobToGemini(() => async (src, mime) => {
      uploadedSources.push(src instanceof ReadableStream);
      if (src instanceof ReadableStream) {
        await drainReader(src.getReader());
      }
      return {
        geminiUri:
          "https://generativelanguage.googleapis.com/v1beta/files/stream-ok",
        mimeType: mime,
      };
    }),
  )(() =>
    ensureGeminiAttachmentIsLink({
      kind: "file",
      mimeType: "image/png",
      fileUri: "https://cdn.example.com/stream-good.png",
    })
  )();
  assertEquals(uploadedSources, [true]);
  assertEquals(
    uploaded.kind === "file" ? uploaded.fileUri : "",
    "https://generativelanguage.googleapis.com/v1beta/files/stream-ok",
  );

  // Anthropic blocks SSRF, forged HTML-as-PNG, and PDF returned for image/png;
  // emits actual validated image/jpeg MIME when server serves JPEG for .png URL
  const anthropicBlocks = await pipe(
    injectMediaDnsResolver(() => publicDns),
    injectMediaFetch(() => spyFetch),
  )(() =>
    attachmentsToContentBlocks([
      {
        kind: "file",
        mimeType: "image/png",
        fileUri: "http://169.254.169.254/anthropic-meta.png",
      },
      {
        kind: "file",
        mimeType: "image/png",
        fileUri: "https://cdn.example.com/forged.png",
      },
      {
        kind: "file",
        mimeType: "image/png",
        fileUri: "https://cdn.example.com/mismatch-pdf.png",
      },
      {
        kind: "file",
        mimeType: "image/png",
        fileUri: "https://cdn.example.com/actual-jpeg.png",
      },
      {
        kind: "file",
        mimeType: "image/png",
        fileUri: "https://cdn.example.com/good.png",
      },
    ])
  )();
  assertEquals(anthropicBlocks?.[0]?.type, "text");
  assertEquals(anthropicBlocks?.[1]?.type, "text");
  assertEquals(anthropicBlocks?.[2]?.type, "text");
  assertEquals(anthropicBlocks?.[3]?.type, "image");
  assert(
    anthropicBlocks?.[3]?.type === "image" &&
      anthropicBlocks[3].source.type === "base64" &&
      anthropicBlocks[3].source.media_type === "image/jpeg",
  );
  assertEquals(anthropicBlocks?.[4]?.type, "image");
  assert(!fetchCalls.some((u) => u.includes("anthropic-meta.png")));

  // Kimi blocks SSRF, forged HTML-as-PNG, and PDF returned for image/png;
  // emits actual validated image/jpeg MIME
  const kimiParts = await pipe(
    injectMediaDnsResolver(() => publicDns),
    injectMediaFetch(() => spyFetch),
  )(() =>
    attachmentsToContentParts([
      {
        kind: "file",
        mimeType: "image/png",
        fileUri: "http://127.0.0.1/kimi-local.png",
      },
      {
        kind: "file",
        mimeType: "image/png",
        fileUri: "https://cdn.example.com/forged.png",
      },
      {
        kind: "file",
        mimeType: "image/png",
        fileUri: "https://cdn.example.com/mismatch-pdf.png",
      },
      {
        kind: "file",
        mimeType: "image/png",
        fileUri: "https://cdn.example.com/actual-jpeg.png",
      },
      {
        kind: "file",
        mimeType: "image/png",
        fileUri: "https://cdn.example.com/good.png",
      },
    ])
  )();
  assertEquals(kimiParts?.[0]?.type, "text");
  assertEquals(kimiParts?.[1]?.type, "text");
  assertEquals(kimiParts?.[2]?.type, "text");
  assert(
    kimiParts?.[3]?.type === "image_url" &&
      kimiParts[3].image_url.url.startsWith("data:image/jpeg;base64,"),
  );
  assertEquals(kimiParts?.[4]?.type, "image_url");
  assert(!fetchCalls.some((u) => u.includes("kimi-local.png")));

  // DeepSeek blocks SSRF and PDF returned for image/png, and uses validated JPEG MIME
  const dsParts = await pipe(
    injectMediaDnsResolver(() => publicDns),
    injectMediaFetch(() => spyFetch),
  )(() =>
    attachmentsToDeepSeekParts([
      {
        kind: "file",
        mimeType: "image/png",
        fileUri: "http://10.0.0.1/internal.png",
      },
      {
        kind: "file",
        mimeType: "image/png",
        fileUri: "https://cdn.example.com/mismatch-pdf.png",
      },
      {
        kind: "file",
        mimeType: "image/png",
        fileUri: "https://cdn.example.com/actual-jpeg.png",
      },
    ])
  )();
  assertEquals(dsParts[0].type, "input_text");
  assertEquals(dsParts[1].type, "input_text");
  assert(
    dsParts[2].type === "input_image" &&
      dsParts[2].image_url.startsWith("data:image/jpeg;base64,"),
  );
  assert(!fetchCalls.some((u) => u.includes("10.0.0.1")));

  // Meta blocks SSRF and renders PDF returned for image/png as input_file (never input_image)
  const metaParts = await pipe(
    injectMediaDnsResolver(() => publicDns),
    injectMediaFetch(() => spyFetch),
  )(() =>
    attachmentsToMetaParts([
      {
        kind: "file",
        mimeType: "image/png",
        fileUri: "http://[::1]/local.png",
      },
      {
        kind: "file",
        mimeType: "image/png",
        fileUri: "https://cdn.example.com/mismatch-pdf.png",
      },
      {
        kind: "file",
        mimeType: "image/png",
        fileUri: "https://cdn.example.com/good.png",
      },
    ])
  )();
  assertEquals(metaParts[0].type, "input_text");
  assertEquals(metaParts[1].type, "input_file");
  assertEquals(metaParts[2].type, "input_image");
  assert(!fetchCalls.some((u) => u.includes("[::1]")));

  // OpenRouter blocks private HTTPS URL even on fallbackUrlAttachmentToOpenRouterParts,
  // renders PDF returned for image/png as input_file (never input_image),
  // and allows public HTTPS URL fallback when oversized
  const orParts = await pipe(
    injectMediaDnsResolver(() => publicDns),
    injectMediaFetch(() => spyFetch),
  )(() =>
    attachmentsToOpenRouterParts([
      {
        kind: "file",
        mimeType: "image/png",
        fileUri: "https://169.254.169.254/meta.png",
      },
      {
        kind: "file",
        mimeType: "image/png",
        fileUri: "https://cdn.example.com/mismatch-pdf.png",
      },
      {
        kind: "file",
        mimeType: "image/png",
        fileUri: "https://cdn.example.com/oversized.png",
      },
    ])
  )();
  assertEquals(orParts[0].type, "input_text");
  assertEquals(orParts[1].type, "input_file");
  assertEquals(orParts[2], {
    type: "input_image",
    image_url: "https://cdn.example.com/oversized.png",
  });
  assert(!fetchCalls.some((u) => u.includes("169.254.169.254")));
});
