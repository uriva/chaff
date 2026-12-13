const englishTimestampFormatter = (timezoneIANA: string) =>
  new Intl.DateTimeFormat("en-US", {
    timeZone: timezoneIANA,
    weekday: "short",
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
    hour12: true,
  });

export const formatInternalSentTimestamp = (
  ts: number,
  timezoneIANA: string,
): string => englishTimestampFormatter(timezoneIANA).format(new Date(ts));

const internalSentPrefix = " — sent ";

export const emptyToolOutputPlaceholder = "(empty tool output)";

const internalSentTimestampShape =
  /(?:(?:Sun|Mon|Tue|Wed|Thu|Fri|Sat),\s+)?(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2},\s+\d{4},\s+\d{1,2}:\d{2}\s+(AM|PM)/;

export const appendInternalSentTimestamp = (
  text: string,
  ts: number,
  timezoneIANA: string,
): string =>
  `${text}${internalSentPrefix}${
    formatInternalSentTimestamp(ts, timezoneIANA)
  }`;

const dashSent = `\\s?[—–-]\\s?sent\\s+${internalSentTimestampShape.source}`;
const suffixPattern = new RegExp(`${dashSent}$`);
const prefixPattern = new RegExp(`^${dashSent}`);

export const globalSentPattern = new RegExp(dashSent, "g");

export const stripAllInternalSentTimestamps = (text: string): string =>
  text.replace(globalSentPattern, "");

const matchesSuffixOrPrefix = (text: string) =>
  suffixPattern.test(text) || prefixPattern.test(text);

export const hasInternalSentTimestampSuffix = (
  text: string,
): boolean => matchesSuffixOrPrefix(text);

export const stripInternalSentTimestampSuffix = (
  text: string,
): string => text.replace(suffixPattern, "").replace(prefixPattern, "");
