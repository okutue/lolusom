//! The keys of rows as text, for the few that are shown in the end.

use std::io;

use arrow::array::{Array, ArrayRef, LargeStringArray, LargeStringBuilder};
use arrow::compute::cast;
use arrow::datatypes::DataType;
use arrow::error::ArrowError;
use lolusom_profile::for_each_text;

use crate::spill::{Piece, Spill};

/// Keys with their text, packed one after another: `| key: u128 | length: u32 | text |`, where the text is
/// `| length: u32 | part | ...` for each column of the key.
#[derive(Default)]
pub struct Names {
    here: Vec<u8>,
    spilled: Vec<Piece>,
}

impl Names {
    pub fn add(&mut self, key: u128, columns: &[LargeStringArray], row: usize) {
        self.here.extend(key.to_le_bytes());
        let parts = columns.iter().map(|column| column.value(row));
        let length: usize = parts.clone().map(|part| 4 + part.len()).sum();
        self.here.extend((length as u32).to_le_bytes());
        for part in parts {
            self.here.extend((part.len() as u32).to_le_bytes());
            self.here.extend(part.as_bytes());
        }
    }

    pub fn size(&self) -> usize {
        self.here.len()
    }

    pub fn spill(&mut self, spill: &mut Spill) -> io::Result<()> {
        if !self.here.is_empty() {
            self.spilled.push(spill.write(&self.here)?);
            self.here = Vec::new();
        }
        Ok(())
    }

    /// The text of one key.
    pub fn find(&self, spill: &Spill, wanted: u128) -> io::Result<Option<Vec<String>>> {
        if let Some(found) = find(&self.here, wanted) {
            return Ok(Some(found));
        }
        for &piece in &self.spilled {
            if let Some(found) = find(&spill.read(piece)?, wanted) {
                return Ok(Some(found));
            }
        }
        Ok(None)
    }
}

fn number(bytes: &mut &[u8]) -> Option<usize> {
    let (number, rest) = bytes.split_first_chunk::<4>()?;
    *bytes = rest;
    Some(u32::from_le_bytes(*number) as usize)
}

fn find(mut bytes: &[u8], wanted: u128) -> Option<Vec<String>> {
    loop {
        let (key, rest) = bytes.split_first_chunk::<16>()?;
        bytes = rest;
        let length = number(&mut bytes)?;
        let (mut text, rest) = bytes.split_at(length);
        bytes = rest;
        if u128::from_le_bytes(*key) == wanted {
            let mut parts = Vec::new();
            while let Some(length) = number(&mut text) {
                let (part, rest) = text.split_at(length);
                parts.push(String::from_utf8_lossy(part).into_owned());
                text = rest;
            }
            return Some(parts);
        }
    }
}

/// A column as text, whatever its type. A null has an empty text.
pub fn as_text(array: &ArrayRef) -> Result<LargeStringArray, ArrowError> {
    let mut texts = LargeStringBuilder::with_capacity(array.len(), array.len() * 12);
    if let DataType::Dictionary(_, values) = array.data_type() {
        return as_text(&cast(array, values)?);
    }
    let nulls = array.logical_nulls();
    let mut row = 0;
    let is_null = |row| nulls.as_ref().is_some_and(|nulls| nulls.is_null(row));
    // It gives only the values that are not null.
    for_each_text(array.as_ref(), |text| {
        while is_null(row) {
            texts.append_value("");
            row += 1;
        }
        texts.append_value(text);
        row += 1;
    })?;
    (row..array.len()).for_each(|_| texts.append_value(""));
    Ok(texts.finish())
}
