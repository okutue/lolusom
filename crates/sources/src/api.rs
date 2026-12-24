//! Records from a web API that gives them a page at a time.
//!
//! Every API pages in its own way, so [`Api`] says how. The danger is stopping too early: each
//! record on a missed page would look like a gap in the data. So whenever it is not certain
//! that all pages were read, this is an error, not a shorter table:
//!
//! - a page that cannot be fetched, after a few tries, or that has no records where they
//!   should be
//! - the same page again, which means the API does not use the page number it is given
//! - an answer that says there is more, when nothing here says how to get it
//! - a different number of records than the API says there are, if it does

use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{Seek, SeekFrom, Write};
use std::time::Duration;

use bytes::Bytes;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue, LINK, RETRY_AFTER};
use reqwest::{Client, StatusCode, redirect};
use serde::{Deserialize, Deserializer};
use serde_json::Value;
use url::Url;

use crate::records::{Records, parse};
use crate::{BatchReader, SourceError, runtime};

/// Times to ask for a page before giving up.
const TRIES: u32 = 5;

/// Longest wait an API may ask for between tries.
const LONGEST_WAIT: Duration = Duration::from_secs(120);

/// How to read an API. Only `url` is always needed.
///
/// Paths, such as `records`, name a field in the answer, with dots for nested ones:
/// `data.items`.
///
/// This has no `Debug`, since `headers` and `params` often hold a password or token.
#[derive(Clone, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Api {
    pub url: String,
    /// Added to the URL, such as filters and the page size.
    #[serde(deserialize_with = "texts")]
    pub params: BTreeMap<String, String>,
    /// Sent with every request, such as `Authorization`.
    pub headers: BTreeMap<String, String>,
    /// Path of the list of records. By default, the answer itself if it is a list, or else
    /// the only list in it.
    pub records: Option<String>,
    /// Path of the next page's URL. Without any paging setting, the `Link` header is used if
    /// there is one, as on GitHub.
    pub next: Option<String>,
    /// Path of the value to send as `cursor_param` to get the next page.
    pub cursor: Option<String>,
    pub cursor_param: Option<String>,
    /// Parameter for the page number. Read until a page is empty.
    pub page_param: Option<String>,
    /// The first page's number: 1 if not given.
    pub first_page: Option<u64>,
    /// Parameter for how many records to skip. Read until a page is empty.
    pub offset_param: Option<String>,
    /// Path of the total number of records, to check that all of them came.
    pub total: Option<String>,
}

#[derive(Clone, Copy)]
enum Paging<'a> {
    LinkHeader,
    Next(&'a str),
    Cursor { path: &'a str, param: &'a str },
    Page(&'a str),
    Offset(&'a str),
}

/// Reads every page. Records go to a temporary file, so they need not fit in memory.
pub fn open_api(api: &Api) -> Result<BatchReader, SourceError> {
    let records = runtime::block_on(api.fetch())?;
    if records.count() == 0 {
        // Without a record there are no columns either.
        return Err(error("there are no records"));
    }
    records.finish()
}

/// Texts, which may also be written as numbers, or as true or false.
fn texts<'de, D: Deserializer<'de>>(from: D) -> Result<BTreeMap<String, String>, D::Error> {
    let values = BTreeMap::<String, Value>::deserialize(from)?;
    let text = |(name, value): (String, Value)| match value {
        Value::String(text) => Ok((name, text)),
        Value::Number(_) | Value::Bool(_) => Ok((name, value.to_string())),
        _ => Err(serde::de::Error::custom(format!(
            "{name:?} is not a text or a number"
        ))),
    };
    values.into_iter().map(text).collect()
}

fn error(message: impl Into<String>) -> SourceError {
    SourceError::Api(message.into())
}

impl Api {
    fn paging(&self) -> Result<Paging<'_>, SourceError> {
        let cursor = match (&self.cursor, &self.cursor_param) {
            (Some(path), Some(param)) => Some(Paging::Cursor { path, param }),
            (None, None) => None,
            _ => return Err(error("cursor and cursor_param go together")),
        };
        let mut ways = [
            self.next.as_deref().map(Paging::Next),
            cursor,
            self.page_param.as_deref().map(Paging::Page),
            self.offset_param.as_deref().map(Paging::Offset),
        ]
        .into_iter()
        .flatten();
        let way = ways.next().unwrap_or(Paging::LinkHeader);
        if ways.next().is_some() {
            return Err(error(
                "give one way of paging: next, cursor, page_param or offset_param",
            ));
        }
        if self.first_page.is_some() && self.page_param.is_none() {
            return Err(error("first_page needs page_param"));
        }
        Ok(way)
    }

    /// The URL with our parameters, and the one for paging if there is one. Each replaces
    /// any of the same name.
    fn url_with(&self, paging: Option<(&str, &str)>) -> Result<Url, SourceError> {
        let mut url = Url::parse(&self.url)
            .ok()
            .filter(|url| matches!(url.scheme(), "http" | "https"))
            .ok_or_else(|| error("url must start with https:// or http://"))?;
        let ours: Vec<(&str, &str)> = self
            .params
            .iter()
            .map(|(name, value)| (name.as_str(), value.as_str()))
            .filter(|(name, _)| paging.is_none_or(|(paging, _)| paging != *name))
            .chain(paging)
            .collect();
        let kept: Vec<(String, String)> = url
            .query_pairs()
            .filter(|(name, _)| ours.iter().all(|(our, _)| our != name))
            .map(|(name, value)| (name.into_owned(), value.into_owned()))
            .collect();
        url.set_query(None);
        if !kept.is_empty() || !ours.is_empty() {
            url.query_pairs_mut().extend_pairs(kept).extend_pairs(ours);
        }
        Ok(url)
    }

    fn client(&self) -> Result<Client, SourceError> {
        let mut headers = HeaderMap::new();
        for (name, value) in &self.headers {
            let bad = || error(format!("header {name:?} is not valid"));
            let header = HeaderName::try_from(name).map_err(|_| bad())?;
            let mut value = HeaderValue::from_str(value).map_err(|_| bad())?;
            value.set_sensitive(true);
            headers.insert(header, value);
        }
        // A redirect to another server would take our headers, and so our token, with it.
        let private = !headers.is_empty();
        let redirects = redirect::Policy::custom(move |attempt| {
            let from = attempt.previous().last().expect("where it came from");
            if attempt.previous().len() > 10 {
                attempt.error("too many redirects")
            } else if private && !same_server(from, attempt.url()) {
                attempt.error("it leads to another server, and the headers are for this one")
            } else if loses_encryption(from, attempt.url()) {
                attempt.error("it leads from https:// to http://, which is not safe")
            } else {
                attempt.follow()
            }
        });
        let mut client = Client::builder();
        if let Some(mut config) = crate::certificates::config() {
            config.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
            client = client.tls_backend_preconfigured(config);
        }
        client
            .user_agent(concat!("lolusom/", env!("CARGO_PKG_VERSION")))
            .default_headers(headers)
            .redirect(redirects)
            // This would tell the next server the address of the one before, and so a token in it.
            .referer(false)
            .connect_timeout(Duration::from_secs(30))
            .timeout(Duration::from_secs(300))
            .build()
            .map_err(|e| error(reason(e)))
    }

    async fn fetch(&self) -> Result<Records, SourceError> {
        let paging = self.paging()?;
        let client = self.client()?;
        let mut records = Records::new()?;

        let mut number = self.first_page.unwrap_or(1);
        let mut url = match paging {
            Paging::Page(param) => self.url_with(Some((param, &number.to_string())))?,
            Paging::Offset(param) => self.url_with(Some((param, "0")))?,
            _ => self.url_with(None)?,
        };
        let mut asked = HashSet::from([url.clone()]);
        let mut pages = HashSet::new();
        let mut had_path = false;
        let mut total = None;

        for page in 1.. {
            let at = |message: String| error(format!("page {page} of {}: {message}", shown(&url)));

            let Page {
                headers,
                body,
                from,
            } = get(&client, &url).await.map_err(at)?;
            let mut answer: Value =
                parse(&body).map_err(|_| at(format!("not JSON: {}", start_of(&body))))?;
            let list = take_records(&mut answer, self.records.as_deref()).map_err(at)?;

            let found = list.len();
            let mut hasher = DefaultHasher::new();
            list.hash(&mut hasher);
            if found > 0 && !pages.insert(hasher.finish()) {
                return Err(at(
                    "the same records as a page before. Either the API does not use the \
                     paging parameter, or it repeats its last page: then give total"
                        .into(),
                ));
            }
            if found == 0
                && let Some(name) = failure(&answer)
            {
                let answer = start_of(answer.to_string().as_bytes());
                return Err(at(format!("no records, but {name:?}: {answer}")));
            }
            for record in list {
                records.push(record)?;
            }

            if let Some(path) = &self.total {
                total = lookup(&answer, path).and_then(Value::as_u64).or(total);
                if total.is_none() {
                    return Err(at(format!("no number at {path:?} for the total")));
                }
            }
            let more = says_more(&answer, &self.around());
            // A total that is lower than what came may be that of one page.
            let complete =
                more != Some(true) && total.is_some_and(|total| records.count() >= total);
            let mut link = |path: &str| {
                had_path |= lookup(&answer, path).is_some();
                text_at(&answer, path)
            };

            let next = match paging {
                _ if more == Some(false) => None,
                Paging::LinkHeader => next_link(&headers).map(|link| join(&from, &link)),
                Paging::Next(path) => link(path).map_err(at)?.map(|link| join(&from, &link)),
                Paging::Cursor { path, param } => link(path)
                    .map_err(at)?
                    .map(|cursor| self.url_with(Some((param, &cursor)))),
                Paging::Page(_) | Paging::Offset(_) if found == 0 || complete => None,
                Paging::Page(param) => {
                    let last = || at("there is no page number after this".to_string());
                    number = number.checked_add(1).ok_or_else(last)?;
                    Some(self.url_with(Some((param, &number.to_string()))))
                }
                Paging::Offset(param) => {
                    Some(self.url_with(Some((param, &records.count().to_string()))))
                }
            };

            let Some(next) = next.transpose()? else {
                // Page numbers and offsets end at an empty page, which is certain. The others
                // end when there is no link to follow, which may only be one we do not see.
                if more == Some(true) {
                    return Err(at(match paging {
                        Paging::LinkHeader => {
                            "the answer says there are more pages, but not how \
                                               to get them: give next, cursor, page_param or \
                                               offset_param"
                        }
                        Paging::Next(_) | Paging::Cursor { .. } => {
                            "the answer says there are more pages, but has nothing at the path \
                             that was given for the next one"
                        }
                        _ => "the answer says there are more pages, but this one has no records",
                    }
                    .into()));
                }
                let certain = complete
                    || more == Some(false)
                    || matches!(paging, Paging::Page(_) | Paging::Offset(_));
                let hint = hint_of_more(&answer, "").or_else(|| match paging {
                    // Nothing was said about paging, or the path is on no page: a higher total
                    // is a warning too.
                    Paging::LinkHeader => higher_total(&answer, records.count()),
                    _ if !had_path => higher_total(&answer, records.count()),
                    _ => None,
                });
                if !certain && let Some(hint) = hint {
                    let how = match paging {
                        Paging::Next(path) | Paging::Cursor { path, .. } => {
                            format!("nothing at {path:?}, the path that was given for the next one")
                        }
                        _ => "not how to get them: give next, cursor, page_param or offset_param"
                            .to_string(),
                    };
                    return Err(at(format!(
                        "there seem to be more pages, since the answer has {hint:?}, but {how}"
                    )));
                }
                break;
            };
            if !self.headers.is_empty() && !same_server(&url, &next) {
                return Err(at(format!(
                    "the next page is on another server, {}, and the headers are for this one",
                    shown(&next)
                )));
            }
            if loses_encryption(&url, &next) {
                return Err(at(
                    "the next page is at an address with http://, which is not safe: if the API has \
                     page numbers or offsets, use page_param or offset_param"
                        .into(),
                ));
            }
            if !asked.insert(next.clone()) {
                return Err(at("the next page is one that was already read".into()));
            }
            url = next;
        }

        if let Some(total) = total
            && total != records.count()
        {
            return Err(error(format!(
                "{} says it has {total} records, but gave {}. They may have changed while reading",
                shown(&url),
                records.count()
            )));
        }
        Ok(records)
    }
}

impl Api {
    /// The objects that the fields for paging are in, as far as the settings tell.
    fn around(&self) -> Vec<&str> {
        let paths = [&self.next, &self.cursor, &self.total, &self.records];
        let paths = paths.into_iter().flatten();
        paths
            .filter_map(|path| Some(path.rsplit_once('.')?.0))
            .collect()
    }
}

struct Page {
    headers: HeaderMap,
    body: Bytes,
    /// Its address, after any redirects.
    from: Url,
}

/// Fetches a whole file, trying again if that fails.
pub(crate) async fn download(url: &Url, file: &mut File) -> Result<(), SourceError> {
    let client = Api::default().client()?;
    let mut attempt = 1;
    loop {
        let problem = match download_once(&client, url, file).await? {
            None => return Ok(()),
            Some(problem) => problem,
        };
        let at = |problem| error_at(url, problem);
        match problem {
            Problem::Final(problem) => return Err(at(problem)),
            Problem::Passing(problem) if attempt == TRIES => {
                return Err(at(format!("{problem} (tried {TRIES} times)")));
            }
            Problem::Passing(_) => {
                tokio::time::sleep(Duration::from_secs(1 << (attempt - 1))).await
            }
        }
        attempt += 1;
    }
}

fn error_at(url: &Url, problem: String) -> SourceError {
    SourceError::InFile(shown(url), Box::new(std::io::Error::other(problem).into()))
}

enum Problem {
    Final(String),
    Passing(String),
}

async fn download_once(
    client: &Client,
    url: &Url,
    file: &mut File,
) -> Result<Option<Problem>, SourceError> {
    file.set_len(0)?;
    file.seek(SeekFrom::Start(0))?;
    // The usual limit is for a page, and a file can take longer.
    let request = client
        .get(url.clone())
        .timeout(Duration::from_secs(24 * 60 * 60));
    let mut response = match request.send().await {
        Ok(response) => response,
        Err(e) if e.is_redirect() || e.is_builder() => return Ok(Some(Problem::Final(reason(e)))),
        Err(e) => return Ok(Some(Problem::Passing(reason(e)))),
    };
    let status = response.status();
    if !status.is_success() {
        let problem = status.to_string();
        return Ok(Some(match is_busy(status) {
            true => Problem::Passing(problem),
            false => Problem::Final(problem),
        }));
    }
    loop {
        match response.chunk().await {
            Ok(Some(chunk)) => file.write_all(&chunk)?,
            Ok(None) => return Ok(None),
            Err(e) => return Ok(Some(Problem::Passing(reason(e)))),
        }
    }
}

fn is_busy(status: StatusCode) -> bool {
    status.is_server_error()
        || status == StatusCode::TOO_MANY_REQUESTS
        || status == StatusCode::REQUEST_TIMEOUT
}

/// Fetches one page, trying again if the server is busy or the connection fails.
async fn get(client: &Client, url: &Url) -> Result<Page, String> {
    let mut attempt = 1;
    loop {
        let (problem, wait) = match client.get(url.clone()).send().await {
            Ok(response) => {
                let status = response.status();
                let headers = response.headers().clone();
                let from = response.url().clone();
                match response.bytes().await {
                    Ok(body) if status.is_success() => {
                        return Ok(Page {
                            headers,
                            body,
                            from,
                        });
                    }
                    Ok(body) => {
                        let problem = format!("{status}: {}", start_of(&body));
                        if !is_busy(status) {
                            return Err(problem);
                        }
                        let wait = headers
                            .get(RETRY_AFTER)
                            .and_then(|v| v.to_str().ok()?.parse().ok())
                            .map(Duration::from_secs);
                        (problem, wait)
                    }
                    Err(e) => (reason(e), None),
                }
            }
            Err(e) if e.is_redirect() || e.is_builder() => return Err(reason(e)),
            Err(e) => (reason(e), None),
        };
        if attempt == TRIES {
            return Err(format!("{problem} (tried {TRIES} times)"));
        }
        // 1, 2, 4, then 8 seconds, unless the server says.
        let wait = wait.unwrap_or(Duration::from_secs(1 << (attempt - 1)));
        if wait > LONGEST_WAIT {
            return Err(format!("{problem} (try again in {} s)", wait.as_secs()));
        }
        tokio::time::sleep(wait).await;
        attempt += 1;
    }
}

/// What went wrong, down to the cause, without the URL: it can hold a token.
fn reason(e: reqwest::Error) -> String {
    crate::to_the_cause(&e.without_url())
}

/// A URL for messages: no password and no parameters, which can hold a token.
fn shown(url: &Url) -> String {
    let port = url.port().map(|p| format!(":{p}")).unwrap_or_default();
    format!("{}{port}{}", url.host_str().unwrap_or_default(), url.path())
}

/// The start of an answer, on one line, for messages.
fn start_of(body: &[u8]) -> String {
    let text = String::from_utf8_lossy(body);
    let line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if line.is_empty() {
        return "an empty answer".into();
    }
    crate::printable(&line.chars().take(200).collect::<String>())
}

/// Whether others could read or change what is sent to `to`, but not to `from`.
fn loses_encryption(from: &Url, to: &Url) -> bool {
    from.scheme() == "https" && to.scheme() != "https"
}

/// Whether what we send to one URL may be sent to the other. Going from `http` to `https` on
/// the same host is fine; the other way is not.
fn same_server(from: &Url, to: &Url) -> bool {
    let made_secure = from.scheme() == "http"
        && to.scheme() == "https"
        && from.port().is_none()
        && to.port().is_none();
    from.host() == to.host() && (from.origin() == to.origin() || made_secure)
}

/// The next page's URL, which may be given without the server.
fn join(url: &Url, link: &str) -> Result<Url, SourceError> {
    url.join(link)
        .map_err(|_| error("the next page's address is not a URL"))
}

/// The URL marked `next` in a header such as `Link: <https://...>; rel="next", <...>; ...`
fn next_link(headers: &HeaderMap) -> Option<String> {
    headers.get_all(LINK).iter().find_map(|header| {
        // Split at the start of each URL, since commas and semicolons can be inside one.
        header.to_str().ok()?.split('<').find_map(|link| {
            let (url, attributes) = link.split_once('>')?;
            attributes
                .split([';', ','])
                .filter_map(|a| a.split_once('='))
                .filter(|(name, _)| name.trim().eq_ignore_ascii_case("rel"))
                .any(|(_, rel)| {
                    rel.trim()
                        .trim_matches('"')
                        .split_whitespace()
                        .any(|rel| rel.eq_ignore_ascii_case("next"))
                })
                .then(|| url.to_string())
        })
    })
}

/// The field at a path. A name with a dot in it, such as `@odata.nextLink`, works too.
fn lookup<'a>(value: &'a Value, path: &str) -> Option<&'a Value> {
    let fields = value.as_object()?;
    fields.get(path).or_else(|| {
        path.match_indices('.')
            .find_map(|(dot, _)| lookup(fields.get(&path[..dot])?, &path[dot + 1..]))
    })
}

fn lookup_mut<'a>(value: &'a mut Value, path: &str) -> Option<&'a mut Value> {
    let fields = value.as_object_mut()?;
    if fields.contains_key(path) {
        return fields.get_mut(path);
    }
    let (dot, _) = path.match_indices('.').find(|(dot, _)| {
        fields
            .get(&path[..*dot])
            .is_some_and(|inner| lookup(inner, &path[dot + 1..]).is_some())
    })?;
    lookup_mut(fields.get_mut(&path[..dot])?, &path[dot + 1..])
}

/// A link or cursor. Nothing, null and empty text all mean there is no next page.
fn text_at(answer: &Value, path: &str) -> Result<Option<String>, String> {
    match lookup(answer, path) {
        None | Some(Value::Null | Value::Bool(false)) => Ok(None),
        Some(Value::String(text)) if text.is_empty() => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(Value::Number(number)) => Ok(Some(number.to_string())),
        Some(_) => Err(format!("{path:?} is not a text or number")),
    }
}

/// Takes the list of records out of an answer.
fn take_records(answer: &mut Value, path: Option<&str>) -> Result<Vec<Value>, String> {
    let list = match path {
        Some(path) => {
            lookup_mut(answer, path).ok_or_else(|| format!("no field {path:?} for the records"))?
        }
        None if answer.is_array() => answer,
        None => {
            let lists: Vec<String> = answer
                .as_object()
                .into_iter()
                .flatten()
                .filter(|(_, value)| value.is_array())
                .map(|(name, _)| name.clone())
                .collect();
            match lists.as_slice() {
                [only] => &mut answer[only.as_str()],
                [] => {
                    return Err(format!(
                        "no list of records in the answer. If it is deeper, give records. It \
                         starts: {}",
                        start_of(answer.to_string().as_bytes())
                    ));
                }
                _ => {
                    return Err(format!(
                        "several lists in the answer, so give records: one of {lists:?}"
                    ));
                }
            }
        }
    };
    match list.take() {
        Value::Array(list) => Ok(list),
        // Some APIs give null for an empty list.
        Value::Null => Ok(Vec::new()),
        _ => Err("the records are not a list".into()),
    }
}

/// A name in small letters without punctuation, so `nextPageToken` and `next_page_token` are
/// the same.
fn plain(name: &str) -> String {
    name.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Names, as [`plain`] gives them, of a yes or no to whether there are more pages.
const MORE: [&str; 4] = ["hasmore", "hasnext", "hasnextpage", "morerecords"];

/// Names, as [`plain`] gives them, of a link or cursor to the next page.
const NEXT: [&str; 10] = [
    "next",
    "nextpage",
    "nexturl",
    "nexturi",
    "nexthref",
    "nextlink",
    "odatanextlink",
    "nextcursor",
    "nexttoken",
    "nextpagetoken",
];

/// Names, as [`plain`] gives them, of an object about the pages.
const ABOUT_PAGES: [&str; 11] = [
    "meta",
    "metadata",
    "page",
    "pageinfo",
    "pages",
    "paging",
    "paginginfo",
    "pagination",
    "links",
    "cursor",
    "cursors",
];

/// What the answer itself says about there being more pages, if anything. Only at the top, in an
/// object about pages, and in those at the paths `around`: elsewhere it is about something else.
/// If there are several, more is more.
fn says_more(answer: &Value, around: &[&str]) -> Option<bool> {
    fn look(value: &Value, path: &str, counts: bool, around: &[&str], found: &mut Option<bool>) {
        for (name, value) in value.as_object().into_iter().flatten() {
            let short = plain(name);
            match value {
                Value::Bool(more) if counts && MORE.contains(&short.as_str()) => {
                    *found = Some(*more || *found == Some(true));
                }
                _ => {
                    let path = format!("{path}{name}");
                    let counts =
                        ABOUT_PAGES.contains(&short.as_str()) || around.contains(&path.as_str());
                    look(value, &format!("{path}."), counts, around, found);
                }
            }
        }
    }
    let mut found = None;
    look(answer, "", true, around, &mut found);
    found
}

/// The name of a field that says the request failed, although the status does not.
fn failure(answer: &Value) -> Option<&str> {
    let is_filled = |value: &Value| match value {
        Value::Null | Value::Bool(false) => false,
        Value::Bool(true) => true,
        Value::Number(number) => number.as_i64() != Some(0),
        Value::String(text) => !text.is_empty(),
        Value::Array(list) => !list.is_empty(),
        Value::Object(fields) => !fields.is_empty(),
    };
    let mut fields = answer.as_object()?.iter();
    fields.find_map(|(name, value)| {
        let is_error = matches!(
            plain(name).as_str(),
            "error" | "errors" | "fault" | "exception"
        );
        (is_error && is_filled(value)).then_some(name.as_str())
    })
}

/// The path of a field that suggests there is a next page. The records are already taken out,
/// so this only sees what is around them.
fn hint_of_more(answer: &Value, parent: &str) -> Option<String> {
    answer.as_object()?.iter().find_map(|(name, value)| {
        let path = format!("{parent}{name}");
        let plain = plain(name);
        let next = NEXT.contains(&plain.as_str());
        let filled = match value {
            Value::Null | Value::Bool(false) => false,
            Value::String(text) => !text.is_empty(),
            _ => true,
        };
        if next && filled {
            return Some(path);
        }
        hint_of_more(value, &format!("{path}."))
    })
}

/// The name of a field that looks like the number of records, and is more than came.
fn higher_total(answer: &Value, came: u64) -> Option<String> {
    answer.as_object()?.iter().find_map(|(name, value)| {
        let total = matches!(
            plain(name).as_str(),
            "count" | "total" | "totalcount" | "totalitems" | "totalrecords" | "totalresults"
        );
        (total && value.as_u64()? > came).then(|| name.clone())
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn paths_reach_nested_and_dotted_names() {
        let answer = json!({"a": {"b": {"c": 1}}, "@odata.nextLink": "x", "a.b": {"d": 2}});
        assert_eq!(lookup(&answer, "a.b.c"), Some(&json!(1)));
        assert_eq!(lookup(&answer, "@odata.nextLink"), Some(&json!("x")));
        assert_eq!(lookup(&answer, "a.b.d"), Some(&json!(2)));
        assert_eq!(lookup(&answer, "a.x"), None);
        for path in ["a.b.c", "a.b.d", "@odata.nextLink", "a.x"] {
            let expected = lookup(&answer, path).cloned();
            assert_eq!(lookup_mut(&mut answer.clone(), path).cloned(), expected);
        }
    }

    #[test]
    fn link_header() {
        let next = |text: &str| {
            let mut headers = HeaderMap::new();
            headers.insert(LINK, HeaderValue::from_str(text).unwrap());
            next_link(&headers)
        };
        let both =
            r#"<https://x/a?ids=1,2;3&page=1>; rel="prev", <https://x/a?page=3>; rel="next""#;
        assert_eq!(next(both).as_deref(), Some("https://x/a?page=3"));
        assert_eq!(next("</b>; title=x; rel=next").as_deref(), Some("/b"));
        assert_eq!(next(r#"<https://x/next>; rel="last""#), None);
        assert_eq!(next(r#"</c>; Rel = "next""#).as_deref(), Some("/c"));
    }

    #[test]
    fn headers_stay_on_their_server() {
        let same = |a: &str, b: &str| same_server(&a.parse().unwrap(), &b.parse().unwrap());
        assert!(same("https://a.com/x", "https://a.com/y?z=1"));
        assert!(same("http://a.com/x", "https://a.com/x"));
        assert!(!same("https://a.com/x", "http://a.com/x"));
        assert!(!same("https://a.com/x", "https://b.com/x"));
        assert!(!same("https://a.com/x", "https://a.com:8443/x"));
        assert!(!same("https://a.com/x", "https://a.com.evil.com/x"));
    }

    #[test]
    fn from_https_only_to_https() {
        let loses = |a: &str, b: &str| loses_encryption(&a.parse().unwrap(), &b.parse().unwrap());
        assert!(loses("https://a.example/x", "http://a.example/x"));
        assert!(!loses("https://a.example/x", "https://b.example/x"));
        assert!(!loses("http://a.example/x", "https://a.example/x"));
        assert!(!loses("http://localhost:1/x", "http://localhost:2/x"));
    }

    #[test]
    fn parameters_replace_those_of_the_same_name() {
        let api = Api {
            url: "https://x/a?page=9&keep=1&size=5".into(),
            params: BTreeMap::from([("size".into(), "100".into()), ("q".into(), "a&b".into())]),
            ..Default::default()
        };
        let url = api.url_with(Some(("page", "2"))).unwrap();
        assert_eq!(url.as_str(), "https://x/a?keep=1&q=a%26b&size=100&page=2");
        let plain = Api {
            url: "https://x/a".into(),
            ..Default::default()
        };
        assert_eq!(plain.url_with(None).unwrap().as_str(), "https://x/a");
    }

    #[test]
    fn hints_of_more_pages() {
        let hint = |answer: Value| hint_of_more(&answer, "");
        assert_eq!(
            hint(json!({"meta": {"nextPageToken": "a"}})).as_deref(),
            Some("meta.nextPageToken")
        );
        assert_eq!(
            hint(json!({"links": {"next": null}, "has_more": false})),
            None
        );
        let more = |answer: Value, around: &[&str]| says_more(&answer, around);
        assert_eq!(
            more(json!({"page": {"hasNextPage": false}}), &[]),
            Some(false)
        );
        assert_eq!(more(json!({"next": "x"}), &[]), None);
        let nested = json!({"account": {"has_more": false}});
        assert_eq!(more(nested.clone(), &[]), None);
        assert_eq!(more(nested, &["account"]), Some(false));
        let two = json!({"has_more": true, "meta": {"has_more": false}});
        assert_eq!(more(two, &[]), Some(true));
    }
}
