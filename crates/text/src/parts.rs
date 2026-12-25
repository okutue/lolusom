//! Parts of a batch that are small enough to work on, also if its texts are very long.

use arrow::array::{Array, AsArray, RecordBatch};
use arrow::datatypes::DataType;

/// Parts of at most this many rows and about this many bytes, in order. A row is never cut.
pub fn parts(batch: &RecordBatch, rows: usize, bytes: usize) -> Vec<RecordBatch> {
    let mut parts = Vec::new();
    for start in (0..batch.num_rows()).step_by(rows) {
        cut(
            batch.slice(start, rows.min(batch.num_rows() - start)),
            bytes,
            &mut parts,
        );
    }
    parts
}

fn cut(batch: RecordBatch, bytes: usize, parts: &mut Vec<RecordBatch>) {
    let (rows, all) = (batch.num_rows(), bytes_of(&batch));
    if rows < 2 || all <= bytes {
        parts.push(batch);
        return;
    }
    let halves = [
        batch.slice(0, rows / 2),
        batch.slice(rows / 2, rows - rows / 2),
    ];
    // Of some types, both halves may still count all that they share: then they would become single rows.
    if halves.iter().all(|half| bytes_of(half) > all / 10 * 9) {
        parts.push(batch);
        return;
    }
    halves.into_iter().for_each(|half| cut(half, bytes, parts));
}

/// About how many bytes the values of these rows take.
pub fn bytes_of(batch: &RecordBatch) -> usize {
    let columns = batch.columns().iter();
    columns.map(|array| bytes_of_array(array.as_ref())).sum()
}

fn bytes_of_array(array: &dyn Array) -> usize {
    use DataType::*;
    let long = |views: &[u128]| {
        views
            .iter()
            .map(|view| *view as u32 as usize)
            .sum::<usize>()
    };
    match array.data_type() {
        // Of these, the text is in buffers that all parts share.
        Utf8View => 16 * array.len() + long(array.as_string_view().views()),
        BinaryView => 16 * array.len() + long(array.as_binary_view().views()),
        // All parts share the values, and each is there once. Unpacked, a value takes its place on every row.
        Dictionary(..) => {
            let values = array.as_any_dictionary().values();
            array.len() * (8 + bytes_of_array(values.as_ref()) / values.len().max(1))
        }
        RunEndEncoded(..) => array.len() * 8,
        // Of these too, all parts have the values of the others.
        List(_) => {
            let list = array.as_list::<i32>();
            let at = |i: usize| list.value_offsets()[i] as usize;
            4 * list.len() + bytes_between(list.values(), at(0), at(list.len()))
        }
        LargeList(_) => {
            let list = array.as_list::<i64>();
            let at = |i: usize| list.value_offsets()[i] as usize;
            8 * list.len() + bytes_between(list.values(), at(0), at(list.len()))
        }
        Map(..) => {
            let map = array.as_map();
            let at = |i: usize| map.value_offsets()[i] as usize;
            let (keys, values) = (map.keys(), map.values());
            let (start, end) = (at(0), at(map.len()));
            bytes_between(keys, start, end) + bytes_between(values, start, end)
        }
        Struct(_) => {
            let columns = array.as_struct().columns().iter();
            columns.map(|column| bytes_of_array(column.as_ref())).sum()
        }
        _ => {
            let size = array.to_data().get_slice_memory_size();
            size.unwrap_or(8 * array.len())
        }
    }
}

fn bytes_between(values: &dyn Array, start: usize, end: usize) -> usize {
    bytes_of_array(values.slice(start, end - start).as_ref())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{
        ArrayRef, DictionaryArray, Float64Array, ListArray, StringArray, StringViewArray,
    };
    use arrow::buffer::OffsetBuffer;
    use arrow::datatypes::{Field, Int32Type};

    use super::*;

    #[test]
    fn long_texts_make_small_parts() {
        let texts: Vec<String> = (0..100)
            .map(|i| format!("{i:03}") + &"x".repeat(if i == 7 { 50_000 } else { 1000 }))
            .collect();
        let arrays: [ArrayRef; 2] = [
            Arc::new(StringArray::from_iter_values(&texts)),
            Arc::new(StringViewArray::from_iter_values(&texts)),
        ];
        for array in arrays {
            let batch = RecordBatch::try_from_iter([("t", array)]).unwrap();
            let few = parts(&batch, 30, usize::MAX);
            assert_eq!(
                few.iter().map(RecordBatch::num_rows).collect::<Vec<_>>(),
                [30, 30, 30, 10]
            );
            let small = parts(&batch, 1000, 10_000);
            assert!(
                small
                    .iter()
                    .all(|part| part.num_rows() == 1 || bytes_of(part) <= 10_000)
            );
            assert!(small.len() < 40);
            assert_eq!(
                arrow::compute::concat_batches(&batch.schema(), &small).unwrap(),
                batch
            );
        }
        // Many different values make no small parts of a column that has each once.
        let many: DictionaryArray<Int32Type> = texts.iter().map(String::as_str).collect();
        let batch = RecordBatch::try_from_iter([("t", Arc::new(many) as ArrayRef)]).unwrap();
        assert!((10..40).contains(&parts(&batch, 1000, 10_000).len()));
        let numbers = Float64Array::from_iter_values((0..40_000).map(f64::from));
        let field = Arc::new(Field::new("item", DataType::Float64, true));
        let offsets = OffsetBuffer::from_lengths([8; 5000]);
        let lists = ListArray::new(field, offsets, Arc::new(numbers), None);
        let batch = RecordBatch::try_from_iter([("l", Arc::new(lists) as ArrayRef)]).unwrap();
        // 68 bytes a row.
        assert!((34..=64).contains(&parts(&batch, 5000, 10_000).len()));
        let none = RecordBatch::new_empty(Arc::new(arrow::datatypes::Schema::empty()));
        assert!(parts(&none, 10, 10).is_empty());
    }
}
