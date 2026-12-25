//! A temporary file for what does not fit in memory.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::sync::{Mutex, PoisonError};

/// Where a piece is in the file: its start and its length.
pub type Piece = (u64, usize);

/// Made at the first write. The system deletes the file when this is dropped.
#[derive(Default)]
pub struct Spill {
    /// Behind a lock, because several threads read it.
    file: Mutex<Option<File>>,
    length: u64,
}

impl Spill {
    pub fn write(&mut self, bytes: &[u8]) -> io::Result<Piece> {
        let file = self.file.get_mut().unwrap_or_else(PoisonError::into_inner);
        let file = match file {
            Some(file) => file,
            none => none.insert(tempfile::tempfile()?),
        };
        file.write_all(bytes)?;
        let piece = (self.length, bytes.len());
        self.length += bytes.len() as u64;
        Ok(piece)
    }

    /// Only after all is written, as reading moves the place to write at.
    pub fn read(&self, (start, length): Piece) -> io::Result<Vec<u8>> {
        let mut bytes = vec![0; length];
        let mut file = self.file.lock().unwrap_or_else(PoisonError::into_inner);
        let file = file.as_mut().expect("a piece is in a file");
        file.seek(SeekFrom::Start(start))?;
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    #[cfg(test)]
    pub fn length(&self) -> u64 {
        self.length
    }
}
