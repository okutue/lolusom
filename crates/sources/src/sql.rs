//! The result of a SQL query, from any database with an ODBC driver.
//!
//! ODBC is the common way for programs to talk to databases: each database has a driver, and
//! a connection string names the driver and the server. SQL Server and PostgreSQL are tested.

use std::sync::Arc;

use arrow::array::{ArrayRef, AsArray, RecordBatch, RecordBatchReader, StringArray};
use arrow::compute::{CastOptions, cast_with_options};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit};
use arrow::error::ArrowError;
use arrow_odbc::odbc_api::sys::SqlDataType;
use arrow_odbc::odbc_api::{
    self, Connection, ConnectionOptions, Cursor, ResultSetMetadata, environment,
};
use arrow_odbc::{ConcurrentOdbcReader, OdbcReaderBuilder, arrow_schema_from};

use crate::{BatchReader, SourceError};

/// Memory for one batch on its way from the database. Two are in use at a time: one being
/// filled and one being read.
const BATCH_BYTES: usize = 32 << 20;

/// Longest text or binary value for columns without a limit of their own, such as
/// `nvarchar(max)`. Room for the longest value is reserved for every row of a batch, so this
/// cannot be very large. A longer value is an error, never cut short.
const LONGEST_VALUE: usize = 64 << 10;

/// SQL Server's number for `datetimeoffset`, which is not in the ODBC standard.
const DATETIMEOFFSET: SqlDataType = SqlDataType(-155);
const GUID: SqlDataType = SqlDataType(-11);

const SQL_SERVER: &str = "Microsoft SQL Server";
const POSTGRESQL: &str = "PostgreSQL";

/// Settings for PostgreSQL's own driver, unless the connection string has them.
const POSTGRESQL_SETTINGS: [(&str, &str); 7] = [
    // True and false, instead of the texts "1" and "0".
    ("BoolsAsChar", "0"),
    // A `numeric` without a size as text. If not, the first rows decide how many decimals
    // there are, and later ones are cut to it.
    ("NumericAs", "12"),
    // Read the result a part at a time, not all of it into memory.
    ("UseDeclareFetch", "1"),
    ("Fetch", "10000"),
    // Line ends as they are, not each \n as \r\n.
    ("LFConversion", "0"),
    // Text without a limit would have one of 255 or 8190 characters.
    ("MaxVarcharSize", "65536"),
    ("MaxLongVarcharSize", "65536"),
];

/// Runs a query and reads its result as a stream of batches.
///
/// `connection` is an ODBC connection string, such as
/// `Driver={ODBC Driver 18 for SQL Server};Server=myserver;Database=sales;Trusted_Connection=yes`.
pub fn open_sql(query: &str, connection: &str) -> Result<BatchReader, SourceError> {
    let (connection, dbms) = connect(connection)?;
    // PostgreSQL's driver adds a command of its own to the query. Without a line of its own, that
    // would be part of a comment at the end.
    let mut cursor = connection
        .into_cursor(&format!("{query}\n"), (), None)
        .map_err(|e| database(e.error))?
        .ok_or(SourceError::NoResult)?;

    // The library panics on these.
    for column in 1..=cursor.num_result_cols().map_err(database)? {
        let column = u16::try_from(column).expect("ODBC counts columns in 16 bits");
        let sql_type = cursor.col_data_type(column).map_err(database)?;
        if let odbc_api::DataType::Numeric { scale, .. } | odbc_api::DataType::Decimal { scale, .. } =
            sql_type
            && !(0..=127).contains(&scale)
        {
            let name = cursor.col_name(column).map_err(database)?;
            return Err(SourceError::Database(format!(
                "column {name:?} is a numeric with a negative scale, which cannot be read: cast it \
                 in the query, for example to numeric(38, 0)"
            )));
        }
    }

    let inferred = arrow_schema_from(&mut cursor, Some(&dbms), false).map_err(database)?;
    let mut fetched = Vec::new();
    let mut wanted = Vec::new();
    let mut fixes = Vec::new();
    for (i, field) in inferred.fields().iter().enumerate() {
        let column = u16::try_from(i + 1).expect("ODBC counts columns in 16 bits");
        let sql_type = cursor.col_data_type(column).map_err(database)?;
        let (fetch, want) = types(field.data_type(), sql_type, &dbms);
        fetched.push(Field::new(field.name(), fetch, field.is_nullable()));
        wanted.push(Field::new(field.name(), want, field.is_nullable()));
        // PostgreSQL writes a uuid in small letters, but ODBC gives it in capitals.
        let is_guid =
            matches!(sql_type, odbc_api::DataType::Other { data_type, .. } if data_type == GUID);
        fixes.push(match sql_type {
            _ if is_guid && dbms == POSTGRESQL => Fix::SmallLetters,
            odbc_api::DataType::Char { .. } | odbc_api::DataType::WChar { .. } => Fix::Padding,
            _ => Fix::Nothing,
        });
    }

    let reader = OdbcReaderBuilder::new()
        .with_schema(Arc::new(Schema::new(fetched)))
        .with_max_bytes_per_batch(BATCH_BYTES)
        .with_max_text_size(LONGEST_VALUE)
        .with_max_binary_size(LONGEST_VALUE)
        // This would also take spaces at the start.
        .trim_fixed_sized_characters(false)
        .with_dbms_name(dbms)
        .build(cursor)
        .and_then(|reader| reader.into_concurrent())
        .map_err(database)?;
    Ok(Box::new(SqlReader {
        schema: Arc::new(Schema::new(wanted)),
        fixes,
        reader: Some(reader),
    }))
}

/// Whether the first column of a query is SQL Server's `datetimeoffset`, a time with a time zone
/// of its own.
pub(crate) fn has_own_time_zone(query: &str, connection: &str) -> Result<bool, SourceError> {
    let (connection, dbms) = connect(connection)?;
    let mut cursor = connection
        .into_cursor(query, (), None)
        .map_err(|e| database(e.error))?
        .ok_or(SourceError::NoResult)?;
    let sql_type = cursor.col_data_type(1).map_err(database)?;
    Ok(dbms == SQL_SERVER
        && matches!(sql_type, odbc_api::DataType::Other { data_type, .. } if data_type == DATETIMEOFFSET))
}

/// Connects, and says which database it is.
fn connect(connection: &str) -> Result<(Connection<'static>, String), SourceError> {
    let env = environment().map_err(database)?;
    let connect =
        |text: &str| env.connect_with_connection_string(text, ConnectionOptions::default());
    let mut connected = connect(connection).map_err(database)?;
    let dbms = connected
        .database_management_system_name()
        .map_err(database)?;
    if dbms == POSTGRESQL {
        // Only now do we know that it needs these. Another maker's driver may refuse them.
        if let Ok(better) = connect(&with_settings(connection, &POSTGRESQL_SETTINGS)) {
            connected = better;
        }
        // It gives a time with a time zone in the zone of the session, without saying which.
        connected
            .execute("SET TIME ZONE 'UTC'", (), None)
            .map_err(database)?;
    }
    Ok((connected, dbms))
}

/// Adds the settings that a connection string does not have yet.
fn with_settings(connection: &str, settings: &[(&str, &str)]) -> String {
    let mut text = connection.trim_end().trim_end_matches(';').to_string();
    let has = |name: &str| {
        connection.split(';').any(|part| {
            part.split_once('=')
                .is_some_and(|(key, _)| key.trim().eq_ignore_ascii_case(name))
        })
    };
    for (name, value) in settings.iter().filter(|(name, _)| !has(name)) {
        text.push_str(&format!(";{name}={value}"));
    }
    text
}

/// How to fetch a column, and the type to turn it into.
fn types(inferred: &DataType, sql: odbc_api::DataType, dbms: &str) -> (DataType, DataType) {
    let microseconds = |zone| DataType::Timestamp(TimeUnit::Microsecond, zone);
    match (inferred, sql) {
        // Arrow's nanosecond times end in 2262, and "no end date" is often stored as
        // 9999-12-31. Microseconds reach far enough, and are what Parquet and Delta use.
        // The seventh decimal that SQL Server's datetime2 can hold is dropped.
        (DataType::Timestamp(TimeUnit::Nanosecond, None), _) => {
            (microseconds(None), microseconds(None))
        }
        // The driver gives these as text: 2026-01-04 23:30:00.0000000 +02:00
        (_, odbc_api::DataType::Other { data_type, .. })
            if data_type == DATETIMEOFFSET && dbms == SQL_SERVER =>
        {
            (DataType::Utf8, microseconds(Some("UTC".into())))
        }
        // Its driver counts the precision of a float in decimal digits, not in bits, which
        // makes a `float8` look small.
        (DataType::Float32, odbc_api::DataType::Float { .. }) if dbms == POSTGRESQL => {
            (DataType::Float64, DataType::Float64)
        }
        // As text first, so that NaN, which a decimal cannot hold, is an error and not zero.
        (DataType::Decimal128(..), _) if dbms == POSTGRESQL => (DataType::Utf8, inferred.clone()),
        _ => (inferred.clone(), inferred.clone()),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fix {
    Nothing,
    SmallLetters,
    /// `char(10)` pads with spaces, which would stop "A1" from matching "A1        ".
    Padding,
}

/// Fetches batches, and turns each column into the type we want.
struct SqlReader<C: Cursor> {
    schema: SchemaRef,
    /// What to do to the text of each column.
    fixes: Vec<Fix>,
    /// None at the end.
    reader: Option<ConcurrentOdbcReader<C>>,
}

impl<C: Cursor + Send + 'static> SqlReader<C> {
    fn convert(&self, batch: &RecordBatch) -> Result<RecordBatch, ArrowError> {
        // By default a value that does not convert becomes null; we want to hear about it.
        let strict = CastOptions {
            safe: false,
            ..Default::default()
        };
        let columns = batch
            .columns()
            .iter()
            .zip(self.schema.fields())
            .zip(&self.fixes)
            .map(
                |((column, field), &fix)| match column.as_string_opt::<i32>() {
                    Some(text) if fix != Fix::Nothing => {
                        let fixed = text.iter().map(|value| {
                            value.map(|value| match fix {
                                Fix::SmallLetters => value.to_ascii_lowercase(),
                                _ => value.trim_end_matches(' ').to_string(),
                            })
                        });
                        Ok(Arc::new(fixed.collect::<StringArray>()) as ArrayRef)
                    }
                    _ => cast_with_options(column, field.data_type(), &strict),
                },
            )
            .collect::<Result<_, _>>()?;
        RecordBatch::try_new(self.schema.clone(), columns)
    }
}

impl<C: Cursor + Send + 'static> Iterator for SqlReader<C> {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(batch) = self.reader.as_mut()?.next() {
            return Some(
                batch
                    .map_err(explain)
                    .and_then(|batch| self.convert(&batch)),
            );
        }
        let cursor = self.reader.take()?.into_cursor();
        let more = cursor.and_then(has_more_columns);
        match more {
            Ok(false) => None,
            Ok(true) => Some(Err(ArrowError::ComputeError(
                "the query gave more than one table, and only the first would be read: it must be \
                 one SELECT"
                    .into(),
            ))),
            Err(e) => Some(Err(ArrowError::ExternalError(Box::new(e)))),
        }
    }
}

/// Whether another table follows, from a second SELECT. Statements that give no table may.
fn has_more_columns(mut cursor: impl Cursor) -> Result<bool, odbc_api::Error> {
    while let Some(mut next) = cursor.more_results()? {
        if next.num_result_cols()? > 0 {
            return Ok(true);
        }
        cursor = next;
    }
    Ok(false)
}

/// Says what to do about a value that is too long, which the library's own message does not.
fn explain(e: ArrowError) -> ArrowError {
    if e.to_string().contains("too large to be written") {
        return ArrowError::ComputeError(format!(
            "a value is longer than {LONGEST_VALUE}: leave its column out of the query, or \
             shorten it there, for example with LEFT(column, 1000)"
        ));
    }
    e
}

impl<C: Cursor + Send + 'static> RecordBatchReader for SqlReader<C> {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

fn database(e: impl std::fmt::Display) -> SourceError {
    // Drivers put line breaks in their messages.
    SourceError::Database(e.to_string().replace('\n', " "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_are_added_unless_there() {
        let settings = [("Fetch", "10"), ("BoolsAsChar", "0")];
        assert_eq!(
            with_settings("Driver={x};fetch = 5; ", &settings),
            "Driver={x};fetch = 5;BoolsAsChar=0"
        );
    }
}
