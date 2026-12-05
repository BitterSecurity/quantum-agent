//! Raw msgpack helpers: splice already-encoded values into a map, and cut a map's values back
//! out as byte ranges, without decoding them (values may hold extension types this side does
//! not interpret).

/// Bytes the next msgpack object at `b[i..]` occupies.
pub(crate) fn skip(b: &[u8], i: usize) -> Option<usize> {
    let t = *b.get(i)?;
    let be = |at: usize, n: usize| -> Option<usize> {
        let s = b.get(at..at + n)?;
        Some(s.iter().fold(0usize, |a, x| a << 8 | *x as usize))
    };
    let seq = |start: usize, count: usize| -> Option<usize> {
        let mut j = start;
        for _ in 0..count {
            j += skip(b, j)?;
        }
        Some(j - i)
    };
    Some(match t {
        0x00..=0x7f | 0xe0..=0xff | 0xc0 | 0xc2 | 0xc3 => 1,
        0x80..=0x8f => return seq(i + 1, (t as usize & 0x0f) * 2),
        0x90..=0x9f => return seq(i + 1, t as usize & 0x0f),
        0xa0..=0xbf => 1 + (t as usize & 0x1f),
        0xc4 | 0xd9 => 2 + be(i + 1, 1)?,
        0xc5 | 0xda => 3 + be(i + 1, 2)?,
        0xc6 | 0xdb => 5 + be(i + 1, 4)?,
        0xc7 => 3 + be(i + 1, 1)?,
        0xc8 => 4 + be(i + 1, 2)?,
        0xc9 => 6 + be(i + 1, 4)?,
        0xca => 5,
        0xcb => 9,
        0xcc | 0xd0 => 2,
        0xcd | 0xd1 => 3,
        0xce | 0xd2 => 5,
        0xcf | 0xd3 => 9,
        0xd4 => 3,
        0xd5 => 4,
        0xd6 => 6,
        0xd7 => 10,
        0xd8 => 18,
        0xdc => return seq(i + 3, be(i + 1, 2)?),
        0xdd => return seq(i + 5, be(i + 1, 4)?),
        0xde => return seq(i + 3, be(i + 1, 2)? * 2),
        0xdf => return seq(i + 5, be(i + 1, 4)? * 2),
        _ => return None,
    })
}

/// A map header and the position of its first key.
fn map_len(b: &[u8], i: usize) -> Option<(usize, usize)> {
    let t = *b.get(i)?;
    match t {
        0x80..=0x8f => Some((t as usize & 0x0f, i + 1)),
        0xde => Some((u16::from_be_bytes([b[i + 1], b[i + 2]]) as usize, i + 3)),
        0xdf => Some((u32::from_be_bytes([b[i + 1], b[i + 2], b[i + 3], b[i + 4]]) as usize, i + 5)),
        _ => None,
    }
}

/// A msgpack string at `b[i..]`.
fn str_at(b: &[u8], i: usize) -> Option<String> {
    let n = skip(b, i)?;
    let v: rmpv::Value = rmpv::decode::read_value(&mut &b[i..i + n]).ok()?;
    v.as_str().map(String::from)
}

/// The entries of the map at `b[i..]`: (string key, raw value bytes).
pub(crate) fn map_entries(b: &[u8], i: usize) -> Option<Vec<(String, &[u8])>> {
    let (n, mut j) = map_len(b, i)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let kl = skip(b, j)?;
        let key = str_at(b, j).unwrap_or_default();
        j += kl;
        let vl = skip(b, j)?;
        out.push((key, &b[j..j + vl]));
        j += vl;
    }
    Some(out)
}

/// A map header for `n` entries.
pub(crate) fn write_map_header(out: &mut Vec<u8>, n: usize) {
    rmp::encode::write_map_len(out, n as u32).expect("map header");
}

pub(crate) fn write_str(out: &mut Vec<u8>, s: &str) {
    rmp::encode::write_str(out, s).expect("str");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splice_and_cut() {
        let inner = rmp_serde::to_vec_named(&serde_json::json!({"x": [1, "two", null, 3.5, {"y": true}]})).unwrap();
        let mut out = Vec::new();
        write_map_header(&mut out, 2);
        write_str(&mut out, "a");
        out.extend_from_slice(&inner);
        write_str(&mut out, "b");
        rmp::encode::write_bin(&mut out, b"raw bytes").unwrap();
        assert_eq!(skip(&out, 0), Some(out.len()));
        let e = map_entries(&out, 0).unwrap();
        assert_eq!(e[0].0, "a");
        assert_eq!(e[0].1, &inner[..]);
        assert_eq!(e[1].0, "b");
    }
}
