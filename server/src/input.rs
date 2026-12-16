//! Bounded reads and strict JSON objects for untrusted local files and requests.

use std::{
    fmt, fs,
    io::{self, Read as _},
    marker::PhantomData,
    path::Path,
};

use serde::{
    Deserialize, Deserializer,
    de::{MapAccess, Visitor, value::MapAccessDeserializer},
};

/// Read a regular file of at most `max_bytes`.
///
/// Directories and named pipes are rejected before and after opening, and the
/// read is bounded even if the file grows.
///
/// # Errors
///
/// Returns the I/O error, `InvalidInput` for a path that is not a regular
/// file, or `InvalidData` for a file above the limit.
pub(crate) fn read_regular(path: &Path, max_bytes: usize) -> io::Result<Vec<u8>> {
    let regular = |metadata: fs::Metadata| {
        if metadata.is_file() {
            Ok(())
        } else {
            Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected a regular file",
            ))
        }
    };
    regular(fs::metadata(path)?)?;
    let file = fs::File::open(path)?;
    regular(file.metadata()?)?;
    let mut bytes = Vec::new();
    file.take((max_bytes as u64).saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("file exceeds {max_bytes} bytes"),
        ));
    }
    Ok(bytes)
}

/// Deserialize a named struct from a JSON object only.
///
/// Serde also accepts positional arrays for named structs. This keeps the
/// derived unknown-field and duplicate-field checks.
pub(crate) fn object<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    struct Object<T>(PhantomData<T>);

    impl<'de, T: Deserialize<'de>> Visitor<'de> for Object<T> {
        type Value = T;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a JSON object")
        }

        fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<T, A::Error> {
            T::deserialize(MapAccessDeserializer::new(map))
        }
    }

    deserializer.deserialize_map(Object(PhantomData))
}
