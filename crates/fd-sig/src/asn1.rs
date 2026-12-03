//! Bounded, panic-free ASN.1 DER/BER scanner for extracting readable X.509
//! Common Name (`2.5.4.3`), Organization (`2.5.4.10`), and Organizational Unit (`2.5.4.11`)
//! strings from PKCS#7 / CMS signature blobs.

/// Maximum recursion depth while traversing constructed ASN.1 containers.
const MAX_DEPTH: usize = 32;
/// Maximum number of TLV nodes visited in a single blob.
const MAX_NODES: usize = 65_536;
/// Maximum number of deduplicated signer strings returned.
const MAX_SIGNERS: usize = 64;
/// Maximum byte length of a single decoded X.509 attribute string.
const MAX_STRING_BYTES: usize = 256;
/// Maximum input slice scanned (8 MiB cap to keep inspection bounded).
const MAX_SCAN_BYTES: usize = 8 * 1024 * 1024;

/// OID `2.5.4.3` (CN - commonName)
const OID_CN: [u8; 3] = [0x55, 0x04, 0x03];
/// OID `2.5.4.10` (O - organizationName)
const OID_O: [u8; 3] = [0x55, 0x04, 0x0A];
/// OID `2.5.4.11` (OU - organizationalUnitName)
const OID_OU: [u8; 3] = [0x55, 0x04, 0x0B];

#[derive(Clone, Copy)]
struct Tlv<'a> {
    tag: u8,
    constructed: bool,
    value: &'a [u8],
    next_pos: usize,
}

/// Extract deduplicated `CN=...`, `O=...`, and `OU=...` attribute strings from a
/// DER/BER-encoded PKCS#7 / X.509 blob.
pub(crate) fn extract_x509_names(blob: &[u8]) -> Vec<String> {
    let slice = if blob.len() > MAX_SCAN_BYTES { &blob[..MAX_SCAN_BYTES] } else { blob };
    let mut out = Vec::new();
    let mut nodes_visited = 0usize;

    walk_container(slice, 0, &mut nodes_visited, &mut out);

    // Fallback linear scan in case outer wrapper uses non-standard framing or
    // embeds X.509 structures inside an opaque OCTET STRING.
    if out.is_empty() {
        linear_oid_scan(slice, &mut out);
    }

    out
}

fn walk_container(data: &[u8], depth: usize, nodes: &mut usize, out: &mut Vec<String>) {
    if depth > MAX_DEPTH || out.len() >= MAX_SIGNERS || *nodes >= MAX_NODES {
        return;
    }

    let mut pos = 0usize;
    let mut prev_oid_label: Option<&'static str> = None;

    while pos < data.len() && out.len() < MAX_SIGNERS && *nodes < MAX_NODES {
        // End-of-contents octets (0x00 0x00) for indefinite-length BER.
        if data[pos] == 0x00 && data.get(pos + 1) == Some(&0x00) {
            break;
        }
        let Some(tlv) = parse_tlv(data, pos, depth) else {
            break;
        };
        *nodes += 1;

        if let Some(label) = prev_oid_label.take() {
            if let Some(decoded) = decode_asn1_string(tlv.tag, tlv.value) {
                push_unique(out, format!("{label}={decoded}"));
            }
        }

        if tlv.tag == 0x06 {
            prev_oid_label = match_x509_oid(tlv.value);
        } else if tlv.constructed {
            walk_container(tlv.value, depth + 1, nodes, out);
        } else if tlv.tag == 0x04 && tlv.value.len() >= 4 && (tlv.value[0] == 0x30 || tlv.value[0] == 0x31) {
            // Some PKCS#7 / CMS containers nest DER inside an OCTET STRING.
            walk_container(tlv.value, depth + 1, nodes, out);
        }

        if tlv.next_pos <= pos {
            break;
        }
        pos = tlv.next_pos;
    }
}

fn linear_oid_scan(data: &[u8], out: &mut Vec<String>) {
    let mut i = 0usize;
    while i + 5 < data.len() && out.len() < MAX_SIGNERS {
        if data[i] == 0x06 && data[i + 1] == 0x03 && data[i + 2] == 0x55 && data[i + 3] == 0x04 {
            let label = match data[i + 4] {
                0x03 => Some("CN"),
                0x0A => Some("O"),
                0x0B => Some("OU"),
                _ => None,
            };
            if let Some(label) = label {
                if let Some(tlv) = parse_tlv(data, i + 5, 0) {
                    if let Some(decoded) = decode_asn1_string(tlv.tag, tlv.value) {
                        push_unique(out, format!("{label}={decoded}"));
                        i = tlv.next_pos;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }
}

fn parse_tlv<'a>(data: &'a [u8], pos: usize, depth: usize) -> Option<Tlv<'a>> {
    if depth > MAX_DEPTH {
        return None;
    }
    let first = *data.get(pos)?;
    let constructed = (first & 0x20) != 0;

    // Handle high-tag-number form cleanly (rare in X.509, skip up to 4 continuation bytes).
    let mut cursor = pos + 1;
    if (first & 0x1F) == 0x1F {
        let mut extra = 0usize;
        loop {
            let b = *data.get(cursor)?;
            cursor += 1;
            extra += 1;
            if (b & 0x80) == 0 {
                break;
            }
            if extra >= 4 {
                return None;
            }
        }
    }

    let len_byte = *data.get(cursor)?;
    cursor += 1;

    if len_byte == 0x80 {
        // Indefinite length (BER): only valid for constructed encodings.
        if !constructed {
            return None;
        }
        let end = find_eoc(data, cursor, depth + 1)?;
        let value = data.get(cursor..end)?;
        return Some(Tlv {
            tag: first,
            constructed,
            value,
            next_pos: end.checked_add(2)?,
        });
    }

    let content_len: usize = if (len_byte & 0x80) == 0 {
        usize::from(len_byte)
    } else {
        let num_octets = usize::from(len_byte & 0x7F);
        if num_octets == 0 || num_octets > 4 {
            return None;
        }
        let len_bytes = data.get(cursor..cursor.checked_add(num_octets)?)?;
        cursor += num_octets;
        let mut len = 0usize;
        for &b in len_bytes {
            len = (len << 8) | usize::from(b);
        }
        len
    };

    let end = cursor.checked_add(content_len)?;
    let value = data.get(cursor..end)?;
    Some(Tlv {
        tag: first,
        constructed,
        value,
        next_pos: end,
    })
}

fn find_eoc(data: &[u8], start: usize, depth: usize) -> Option<usize> {
    if depth > MAX_DEPTH {
        return None;
    }
    let mut pos = start;
    while pos + 1 < data.len() {
        if data[pos] == 0x00 && data[pos + 1] == 0x00 {
            return Some(pos);
        }
        let tlv = parse_tlv(data, pos, depth + 1)?;
        if tlv.next_pos <= pos {
            return None;
        }
        pos = tlv.next_pos;
    }
    None
}

fn match_x509_oid(oid: &[u8]) -> Option<&'static str> {
    if oid == OID_CN {
        Some("CN")
    } else if oid == OID_O {
        Some("O")
    } else if oid == OID_OU {
        Some("OU")
    } else {
        None
    }
}

fn decode_asn1_string(tag: u8, bytes: &[u8]) -> Option<String> {
    if bytes.is_empty() || bytes.len() > MAX_STRING_BYTES {
        return None;
    }
    let s = match tag {
        // UTF8String, PrintableString, IA5String, T61String
        0x0C | 0x13 | 0x14 | 0x16 => std::str::from_utf8(bytes).ok()?.trim().to_string(),
        // BMPString (UCS-2 / UTF-16BE)
        0x1E => {
            if bytes.len() % 2 != 0 {
                return None;
            }
            let units: Vec<u16> = bytes
                .chunks_exact(2)
                .map(|c| u16::from_be_bytes([c[0], c[1]]))
                .collect();
            String::from_utf16(&units).ok()?.trim().to_string()
        }
        _ => return None,
    };
    if s.is_empty() || !s.chars().all(is_safe_printable) {
        return None;
    }
    Some(s)
}

fn is_safe_printable(c: char) -> bool {
    !c.is_control()
}

fn push_unique(out: &mut Vec<String>, item: String) {
    if out.len() < MAX_SIGNERS && !out.iter().any(|existing| existing == &item) {
        out.push(item);
    }
}
