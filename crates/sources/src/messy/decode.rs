//! Turns the bytes of a file into UTF-8. An encoding is never guessed: a wrong guess makes `Ã©` of `é`
//! without a word.

use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use encoding_rs::{DecoderResult, Encoding, UTF_8, UTF_16BE, UTF_16LE};

use crate::SourceError;

const PART: usize = 1 << 16;

/// An encoding by its name on the web, or in Python: `latin-1`, `utf_16_le`, `utf-8-sig`.
fn named(name: &str) -> Option<&'static Encoding> {
    let name = name.trim().to_ascii_lowercase().replace('_', "-");
    let name = match name.as_str() {
        // On the web this is windows-1252, which reads any byte as some letter.
        "ascii" | "us-ascii" | "ansi-x3.4-1968" | "utf-8-sig" => "utf-8".to_string(),
        "latin-1" => "latin1".to_string(),
        "latin9" | "latin-9" => "iso-8859-15".to_string(),
        "utf-16-le" => "utf-16le".to_string(),
        "utf-16-be" => "utf-16be".to_string(),
        _ => name
            .replace("iso8859-", "iso-8859-")
            .replace("iso2022-", "iso-2022-"),
    };
    let with_underscore = || Encoding::for_label(name.replace('-', "_").as_bytes());
    Encoding::for_label(name.as_bytes()).or_else(with_underscore)
}

/// An error for what is no text at all.
pub(super) fn check_kind(path: &Path) -> Result<(), SourceError> {
    let wrong = |what: &str| Err(SourceError::Csv(what.to_string()));
    if path.is_dir() {
        return wrong("this is a folder: a messy file is read by itself");
    }
    let mut start = Vec::new();
    File::open(path)?.take(4).read_to_end(&mut start)?;
    match start.as_slice() {
        [b'P', b'K', 3, 4] => {
            wrong("this is a zip file, as Excel files are: unpack it, or save it as CSV, first")
        }
        [0x1f, 0x8b, ..] => wrong("this is compressed: unpack it first"),
        b"PAR1" => wrong("this is a Parquet file, which is not messy: pass its path itself"),
        _ => Ok(()),
    }
}

/// The text of a file, as bytes in UTF-8.
pub(super) enum Decoded {
    /// It is in UTF-8, as it is. Whoever reads it checks that.
    AsIs(BufReader<File>),
    From(Box<Decoding>),
}

pub(super) struct Decoding {
    input: BufReader<File>,
    decoder: encoding_rs::Decoder,
    text: String,
    given: usize,
    ended: bool,
}

pub(super) fn open(path: &Path, encoding: Option<&str>) -> Result<Decoded, SourceError> {
    let mut file = File::open(path)?;
    let mut start = Vec::new();
    file.by_ref().take(3).read_to_end(&mut start)?;
    let (marked, mark) = Encoding::for_bom(&start).unzip();
    let asked = match encoding {
        None => UTF_8,
        Some(name) => named(name).ok_or_else(|| {
            SourceError::Csv(format!(
                "unknown encoding {name:?}: use a name such as \"windows-1252\", \"utf-16\" or \"shift_jis\""
            ))
        })?,
    };
    // The mark at the start of a file is certain; a name may only be a guess.
    let encoding = match marked {
        Some(marked) if marked == UTF_8 || marked == UTF_16LE || marked == UTF_16BE => marked,
        _ => asked,
    };
    file.seek(SeekFrom::Start(mark.unwrap_or(0) as u64))?;
    let input = BufReader::with_capacity(PART, file);
    if encoding == UTF_8 {
        return Ok(Decoded::AsIs(input));
    }
    Ok(Decoded::From(Box::new(Decoding {
        input,
        decoder: encoding.new_decoder_without_bom_handling(),
        text: String::with_capacity(4 * PART),
        given: 0,
        ended: false,
    })))
}

pub(super) fn not_utf8(line: u64) -> SourceError {
    SourceError::Csv(format!(
        "line {line} is not UTF-8. Pass the encoding of the file, such as encoding=\"windows-1252\""
    ))
}

pub(super) fn text(bytes: Vec<u8>, line: usize) -> Result<String, SourceError> {
    String::from_utf8(bytes).map_err(|_| not_utf8(line as u64))
}

impl Decoding {
    fn more(&mut self) -> io::Result<()> {
        self.text.clear();
        self.given = 0;
        while self.text.is_empty() && !self.ended {
            let part = self.input.fill_buf()?;
            let last = part.is_empty();
            let (result, read) =
                (self.decoder).decode_to_string_without_replacement(part, &mut self.text, last);
            self.input.consume(read);
            if let DecoderResult::Malformed(..) = result {
                let name = self.decoder.encoding().name();
                let message = format!("the file has bytes that are no text in {name}");
                return Err(io::Error::new(io::ErrorKind::InvalidData, message));
            }
            self.ended = last && result == DecoderResult::InputEmpty;
        }
        Ok(())
    }
}

impl BufRead for Decoded {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        match self {
            Decoded::AsIs(input) => input.fill_buf(),
            Decoded::From(from) => {
                if from.given == from.text.len() {
                    from.more()?;
                }
                Ok(&from.text.as_bytes()[from.given..])
            }
        }
    }

    fn consume(&mut self, amount: usize) {
        match self {
            Decoded::AsIs(input) => input.consume(amount),
            Decoded::From(from) => from.given += amount,
        }
    }
}

impl Read for Decoded {
    fn read(&mut self, into: &mut [u8]) -> io::Result<usize> {
        let part = self.fill_buf()?;
        let amount = part.len().min(into.len());
        into[..amount].copy_from_slice(&part[..amount]);
        self.consume(amount);
        Ok(amount)
    }
}
