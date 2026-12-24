//! Which certificates to trust on Linux, for secure connections.
//!
//! The usual way there reads the system's list of trusted certificates with a strict library,
//! and that fails in Microsoft Fabric, for two reasons:
//!
//! - Its list is in OpenSSL's own form ("TRUSTED CERTIFICATE"), which that library cannot read.
//! - Its connections to OneLake go through a relay, whose certificate is in that list itself, and
//!   is marked as one that signs others. The library never takes such a one from a server.
//!
//! OpenSSL, and so Python, accepts both. We do the same here, with the same checks: we trust only
//! what the list of the system trusts, and the dates, the name and the key of the server must be
//! right. Where the system has no list at all, we use that of Mozilla, which comes with us.

use std::collections::HashSet;
use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use base64::Engine;
use base64::prelude::BASE64_STANDARD;
use futures::future::BoxFuture;
use object_store::ClientConfigKey as Key;
use object_store::ClientOptions;
use object_store::client::{
    HttpClient, HttpConnector, HttpError, HttpRequest, HttpResponse, HttpService, ReqwestConnector,
};
use reqwest::header::{AUTHORIZATION, HeaderValue};
use rustls::client::WebPkiServerVerifier;
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{CryptoProvider, aws_lc_rs};
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::server::ParsedCertificate;
use rustls::{
    CertificateError, ClientConfig, DigitallySignedStruct, Error, RootCertStore, SignatureScheme,
};

/// How to make secure connections here. None on Windows and macOS: there, the system itself is
/// asked whether it trusts a server.
pub(crate) fn config() -> Option<ClientConfig> {
    static CONFIG: OnceLock<Option<ClientConfig>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            if cfg!(any(windows, target_vendor = "apple")) {
                return None;
            }
            // Without a config, the usual way is tried, and says what is wrong.
            trusting(system()).ok()
        })
        .clone()
}

/// Accepts the servers that these certificates vouch for.
fn trusting(certificates: Vec<CertificateDer<'static>>) -> Result<ClientConfig, Error> {
    let crypto = CryptoProvider::get_default()
        .cloned()
        .unwrap_or_else(|| Arc::new(aws_lc_rs::default_provider()));
    let mut roots = RootCertStore::empty();
    roots.add_parsable_certificates(certificates.iter().cloned());
    let signed = WebPkiServerVerifier::builder_with_provider(roots.into(), crypto.clone())
        .build()
        .map_err(|e| Error::General(e.to_string()))?;
    let verifier = Verifier {
        signed,
        certificates: certificates.into_iter().collect(),
    };
    Ok(ClientConfig::builder_with_provider(crypto)
        .with_safe_default_protocol_versions()?
        .dangerous() // The name of the function for any verifier that is not the usual one.
        .with_custom_certificate_verifier(Arc::new(verifier))
        .with_no_client_auth())
}

#[cfg(test)]
pub(crate) fn mozilla() -> ClientConfig {
    trusting(webpki_root_certs::TLS_SERVER_ROOT_CERTS.to_vec()).unwrap()
}

#[derive(Debug)]
struct Verifier {
    /// The usual check: a certificate signed by one we trust.
    signed: Arc<WebPkiServerVerifier>,
    /// The ones we trust.
    certificates: HashSet<CertificateDer<'static>>,
}

impl ServerCertVerifier for Verifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        server_name: &ServerName<'_>,
        ocsp_response: &[u8],
        now: UnixTime,
    ) -> Result<ServerCertVerified, Error> {
        let usual = self.signed.verify_server_cert(
            end_entity,
            intermediates,
            server_name,
            ocsp_response,
            now,
        );
        match usual {
            // The server shows a certificate that is marked as one that signs others. If it is
            // one we trust, then its owner could sign any other for this server as well, so
            // taking it from the server itself gives nothing away. This error comes after the
            // check of the dates, and before that of the name. That the server has the key is
            // checked by the functions below.
            Err(error) if signs_others(&error) && self.certificates.contains(end_entity) => {
                let certificate = ParsedCertificate::try_from(end_entity)?;
                rustls::client::verify_server_name(&certificate, server_name)?;
                Ok(ServerCertVerified::assertion())
            }
            usual => usual,
        }
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        self.signed.verify_tls12_signature(message, cert, dss)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        self.signed.verify_tls13_signature(message, cert, dss)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.signed.supported_verify_schemes()
    }
}

fn signs_others(error: &Error) -> bool {
    let Error::InvalidCertificate(CertificateError::Other(other)) = error else {
        return false;
    };
    matches!(
        other.0.downcast_ref(),
        Some(webpki::Error::CaUsedAsEndEntity)
    )
}

/// The certificates that this system trusts, or else those of Mozilla.
fn system() -> Vec<CertificateDer<'static>> {
    // The list that `SSL_CERT_FILE` and `SSL_CERT_DIR` point to, or that in the usual places.
    let mut found = rustls_native_certs::load_native_certs().certs;
    if let Some(file) = std::env::var_os("SSL_CERT_FILE") {
        found.extend(openssl_file(Path::new(&file)));
    }
    if found.is_empty() {
        // The settings point to nothing we can use, so the usual places were not looked at yet.
        found = [
            "/etc/ssl/certs/ca-certificates.crt",
            "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem",
            "/etc/pki/tls/certs/ca-bundle.crt",
            "/etc/ssl/ca-bundle.pem",
            "/etc/ssl/cert.pem",
        ]
        .iter()
        .map(|file| rustls_native_certs::load_certs_from_paths(Some(Path::new(file)), None).certs)
        .find(|certificates| !certificates.is_empty())
        .unwrap_or_default();
    }
    if found.is_empty() {
        found = webpki_root_certs::TLS_SERVER_ROOT_CERTS.to_vec();
    }
    found
}

fn openssl_file(file: &Path) -> Vec<CertificateDer<'static>> {
    std::fs::read(file).map_or_else(
        |_| Vec::new(),
        |text| openssl_certificates(&String::from_utf8_lossy(&text)),
    )
}

/// The certificates in OpenSSL's own form that are trusted for servers.
fn openssl_certificates(text: &str) -> Vec<CertificateDer<'static>> {
    text.split("-----BEGIN TRUSTED CERTIFICATE-----")
        .skip(1)
        .filter_map(|rest| {
            let (body, _) = rest.split_once("-----END TRUSTED CERTIFICATE-----")?;
            let body: String = body.split_whitespace().collect();
            let bytes = BASE64_STANDARD.decode(body).ok()?;
            // The certificate, and then what it may be used for.
            let (certificate, rest) = element(&bytes)?;
            (certificate.tag == SEQUENCE && for_servers(rest)?)
                .then(|| CertificateDer::from(certificate.whole.to_vec()))
        })
        .collect()
}

const SEQUENCE: u8 = 0x30;
const OBJECT_ID: u8 = 0x06;
/// What is refused, where [`SEQUENCE`] is what is trusted.
const REFUSED: u8 = 0xa0;
/// The use "server authentication", 1.3.6.1.5.5.7.3.1.
const SERVERS: &[u8] = &[0x2b, 6, 1, 5, 5, 7, 3, 1];
/// Any use, 2.5.29.37.0.
const ANY: &[u8] = &[0x55, 0x1d, 0x25, 0];

/// Whether the part after a certificate lets it be used for servers. The rules are OpenSSL's: not
/// if that use is refused, and if there is a list of trusted uses, only if it is in there. None
/// if the part cannot be read, so then the certificate is not trusted.
fn for_servers(part: &[u8]) -> Option<bool> {
    if part.is_empty() {
        return Some(true);
    }
    let (part, after) = element(part)?;
    if part.tag != SEQUENCE || !after.is_empty() {
        return None;
    }
    let mut trusted = true;
    let mut rest = part.content;
    while !rest.is_empty() {
        let (list, after) = element(rest)?;
        rest = after;
        // Other tags are a name and a key id.
        if list.tag == SEQUENCE || list.tag == REFUSED {
            let mut found = false;
            let mut uses = list.content;
            while !uses.is_empty() {
                let (used, after) = element(uses)?;
                uses = after;
                if used.tag != OBJECT_ID {
                    return None;
                }
                found |= used.content == SERVERS || used.content == ANY;
            }
            trusted &= found == (list.tag == SEQUENCE);
        }
    }
    Some(trusted)
}

/// One element of DER, the form that certificates are in.
struct Element<'a> {
    tag: u8,
    content: &'a [u8],
    whole: &'a [u8],
}

/// The first element, and what comes after it.
fn element(bytes: &[u8]) -> Option<(Element<'_>, &[u8])> {
    let (&tag, rest) = bytes.split_first()?;
    let (&first, rest) = rest.split_first()?;
    // A short length is one byte. For a longer one, that byte says how many bytes it has.
    let (length, rest) = if first < 0x80 {
        (usize::from(first), rest)
    } else {
        let (length, rest) = rest.split_at_checked(usize::from(first & 0x7f))?;
        if length.is_empty() || length.len() > 4 {
            return None;
        }
        let length = length
            .iter()
            .fold(0, |sum, &byte| sum << 8 | usize::from(byte));
        (length, rest)
    };
    let (content, after) = rest.split_at_checked(length)?;
    let whole = &bytes[..bytes.len() - after.len()];
    Some((
        Element {
            tag,
            content,
            whole,
        },
        after,
    ))
}

/// Makes the connections of a store in our way.
#[derive(Debug)]
pub(crate) struct Connector {
    /// That of [`config`].
    pub(crate) config: Option<ClientConfig>,
    /// To send with every request.
    pub(crate) password: Option<HeaderValue>,
}

impl HttpConnector for Connector {
    fn connect(&self, options: &ClientOptions) -> object_store::Result<HttpClient> {
        let ours = self.config.as_ref().and_then(|c| client(options, c));
        let client = match ours {
            Some(client) => client.map(HttpClient::new).map_err(|e| {
                let source = Box::new(e);
                object_store::Error::Generic {
                    store: "HTTP client",
                    source,
                }
            }),
            None => ReqwestConnector::default().connect(options),
        }?;
        Ok(match self.password.clone() {
            Some(password) => HttpClient::new(WithPassword { client, password }),
            None => client,
        })
    }
}

/// Sends a password with every request. After a redirect to another server, the client below this
/// one leaves it out.
#[derive(Debug)]
struct WithPassword {
    client: HttpClient,
    password: HeaderValue,
}

impl HttpService for WithPassword {
    fn call<'a, 'b>(
        &'a self,
        mut request: HttpRequest,
    ) -> BoxFuture<'b, Result<HttpResponse, HttpError>>
    where
        'a: 'b,
        Self: 'b,
    {
        let headers = request.headers_mut();
        headers.insert(AUTHORIZATION, self.password.clone());
        Box::pin(self.client.execute(request))
    }
}

/// A client as the store itself would make it, but with our config. None if there is an option
/// that we do not know how to follow, such as one about certificates.
fn client(
    options: &ClientOptions,
    config: &ClientConfig,
) -> Option<reqwest::Result<reqwest::Client>> {
    let usual = ClientOptions::new();
    let other = [
        Key::AllowInvalidCertificates,
        Key::NoSystemCertificates,
        Key::Http1Only,
        Key::Http2KeepAliveInterval,
        Key::Http2KeepAliveTimeout,
        Key::Http2KeepAliveWhileIdle,
        Key::Http2MaxFrameSize,
        Key::Http2Only,
        Key::PoolIdleTimeout,
        Key::PoolMaxIdlePerHost,
        Key::ProxyUrl,
        Key::ProxyCaCertificate,
        Key::ProxyExcludes,
        Key::RandomizeAddresses,
    ];
    if other
        .iter()
        .any(|key| options.get_config_value(key) != usual.get_config_value(key))
    {
        return None;
    }
    let mut client = reqwest::Client::builder()
        .tls_backend_preconfigured(config.clone())
        .http1_only()
        // Sizes of files are those of the answers, so these must not be packed.
        .no_gzip()
        .user_agent(
            options
                .get_config_value(&Key::UserAgent)
                .unwrap_or_else(|| concat!("lolusom/", env!("CARGO_PKG_VERSION")).to_string()),
        )
        .https_only(options.get_config_value(&Key::AllowHttp)?.parse::<bool>() != Ok(true));
    if let Some(text) = options.get_config_value(&Key::Timeout) {
        client = client.timeout(duration(&text)?);
    }
    if let Some(text) = options.get_config_value(&Key::ConnectTimeout) {
        client = client.connect_timeout(duration(&text)?);
    }
    if let Some(text) = options.get_config_value(&Key::ReadTimeout) {
        client = client.read_timeout(duration(&text)?);
    }
    Some(client.build())
}

/// A time such as `30s` or `1m 30s`.
fn duration(text: &str) -> Option<Duration> {
    let mut sum = Duration::ZERO;
    for part in text.split_whitespace() {
        let digits = part.find(|c: char| !c.is_ascii_digit())?;
        let (number, unit) = part.split_at(digits);
        let number: u64 = number.parse().ok()?;
        sum += match unit {
            "ms" => Duration::from_millis(number),
            "s" | "sec" | "secs" | "second" | "seconds" => Duration::from_secs(number),
            "m" | "min" | "mins" | "minute" | "minutes" => {
                Duration::from_secs(number.checked_mul(60)?)
            }
            "h" | "hr" | "hour" | "hours" => Duration::from_secs(number.checked_mul(3600)?),
            _ => return None,
        };
    }
    Some(sum)
}

#[cfg(test)]
mod tests {
    use super::*;

    // One certificate made for these tests, marked as one that signs others, for the server
    // "relay.test". Its key is thrown away. The files differ only in what it may be used for.
    const TRUSTED: &str = include_str!("../tests/certificates/trusted.pem");
    const PLAIN: &str = include_str!("../tests/certificates/plain.pem");
    const REFUSED: &str = include_str!("../tests/certificates/refused.pem");
    const EMAIL: &str = include_str!("../tests/certificates/email.pem");

    fn verify(
        trusted: Vec<CertificateDer<'static>>,
        server: &str,
        now: UnixTime,
    ) -> Result<(), String> {
        let shown = openssl_certificates(TRUSTED).remove(0);
        let crypto = Arc::new(aws_lc_rs::default_provider());
        let mut roots = RootCertStore::empty();
        roots.add_parsable_certificates(trusted.iter().cloned());
        let verifier = Verifier {
            signed: WebPkiServerVerifier::builder_with_provider(roots.into(), crypto)
                .build()
                .unwrap(),
            certificates: trusted.into_iter().collect(),
        };
        let server = ServerName::try_from(server.to_string()).unwrap();
        verifier
            .verify_server_cert(&shown, &[], &server, &[], now)
            .map(drop)
            .map_err(|e| format!("{e:?}"))
    }

    #[test]
    fn openssl_lists_are_read_with_what_they_allow() {
        assert_eq!(openssl_certificates(TRUSTED).len(), 1);
        assert_eq!(openssl_certificates(PLAIN).len(), 1);
        assert_eq!(
            openssl_certificates(&format!("{PLAIN}\n# x\n{TRUSTED}")).len(),
            2
        );
        assert!(openssl_certificates(REFUSED).is_empty());
        assert!(openssl_certificates(EMAIL).is_empty());
        // Cut off, or not a certificate at all.
        assert!(openssl_certificates(&TRUSTED[..TRUSTED.len() / 2]).is_empty());
        for body in ["", "MA==", "MIQ=", "MIT/////", "!"] {
            let text = format!(
                "-----BEGIN TRUSTED CERTIFICATE-----\n{body}\n-----END TRUSTED CERTIFICATE-----"
            );
            assert!(openssl_certificates(&text).is_empty(), "{body}");
        }
    }

    #[test]
    fn a_server_may_show_a_certificate_that_is_itself_trusted() {
        let relay = || openssl_certificates(TRUSTED);
        let now = UnixTime::now();
        assert_eq!(verify(relay(), "relay.test", now), Ok(()));

        // Another server, a system that does not trust it, and a time before it was made.
        let error = verify(relay(), "other.test", now).unwrap_err();
        assert!(error.contains("NotValidForName"), "{error}");
        let mozilla = webpki_root_certs::TLS_SERVER_ROOT_CERTS.to_vec();
        assert!(verify(mozilla, "relay.test", now).is_err());
        let early = UnixTime::since_unix_epoch(Duration::from_secs(1_000_000_000));
        let error = verify(relay(), "relay.test", early).unwrap_err();
        assert!(error.contains("NotValidYet"), "{error}");
    }

    #[test]
    fn the_list_of_mozilla_can_be_used() {
        let mozilla = webpki_root_certs::TLS_SERVER_ROOT_CERTS.to_vec();
        assert!(mozilla.len() > 50);
        assert!(trusting(Vec::new()).is_err());
    }

    #[test]
    fn options_are_followed_or_left_to_the_store() {
        let config = mozilla();
        let made = |options| client(&options, &config).map(|client| client.is_ok());
        assert_eq!(made(ClientOptions::new()), Some(true));
        let hour = Duration::from_secs(3600);
        assert_eq!(made(ClientOptions::new().with_timeout(hour)), Some(true));
        assert_eq!(
            made(ClientOptions::new().with_timeout_disabled()),
            Some(true)
        );
        assert_eq!(made(ClientOptions::new().with_proxy_url("http://a")), None);

        assert_eq!(duration("1m 30s"), Some(Duration::from_secs(90)));
        assert_eq!(duration("250ms"), Some(Duration::from_millis(250)));
        assert_eq!(duration("30"), None);
        assert_eq!(duration("3 weeks"), None);
    }
}
