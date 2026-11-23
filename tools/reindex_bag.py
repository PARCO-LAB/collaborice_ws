#!/usr/bin/env python3
"""Reindex an unindexed (interrupted recording) ROS 1 bag, format 2.0, so that rosbags / rosbag can read it.

usage: python tools/reindex_bag.py in.bag out.bag
Chunks (lz4 / bz2 / none) are copied as they are; the index data records are rebuilt, an incomplete trailing chunk or record is
dropped, then the connection and chunk-info records are appended and the bag header (chunk_count, conn_count, index_pos) is patched.
Format: http://wiki.ros.org/Bags/Format/2.0
"""
import argparse
import bz2
import os
import struct
from collections import Counter, defaultdict

import lz4.frame

MAGIC = b'#ROSBAG V2.0\n'


def parse_fields(buf):
    out, i = {}, 0
    while i < len(buf):
        n, = struct.unpack_from('<I', buf, i)
        k, _, v = buf[i + 4:i + 4 + n].partition(b'=')
        out[k.decode()] = v
        i += 4 + n
    return out


def record(fields, data=b''):
    hdr = b''.join(struct.pack('<I', len(k) + 1 + len(v)) + k.encode() + b'=' + v for k, v in fields)
    return struct.pack('<I', len(hdr)) + hdr + struct.pack('<I', len(data)) + data


def read_record(f, size):
    """(header bytes, fields, data, end offset) of the record at the current position, None if truncated."""
    start = f.tell()
    raw = f.read(4)
    if len(raw) < 4:
        return None
    hl, = struct.unpack('<I', raw)
    hdr = f.read(hl)
    raw = f.read(4)
    if len(hdr) < hl or len(raw) < 4:
        return None
    dl, = struct.unpack('<I', raw)
    if f.tell() + dl > size:
        return None
    return hdr, parse_fields(hdr), f.read(dl), f.tell()


def decompress(comp, data):
    return {b'lz4': lz4.frame.decompress, b'bz2': bz2.decompress, b'none': lambda d: d}[comp](data)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('inp')
    ap.add_argument('out')
    args = ap.parse_args()
    size = os.path.getsize(args.inp)
    conns = {}                                             # conn id -> (header fields bytes, data)
    counts, chunks, valid_end = Counter(), [], 0
    with open(args.inp, 'rb') as f, open(args.out, 'wb') as out:
        assert f.read(len(MAGIC)) == MAGIC, 'not a ROS bag 2.0'
        out.write(MAGIC)
        _, _, hdata, hend = read_record(f, size)           # bag header record (padded): same size is written back at the end
        header_size = hend - len(MAGIC)
        out.write(b'\0' * header_size)
        while True:
            start = f.tell()
            rec = read_record(f, size)
            if rec is None:
                break
            hdr, fl, data, end = rec
            op = fl['op'][0]
            if op == 5:                                    # chunk: copy it and rebuild its index records
                comp = fl['compression']
                try:
                    inner = decompress(comp, data)
                except Exception:
                    break                                  # damaged chunk: stop here
                pos, per_conn, tmin, tmax, ok = 0, defaultdict(list), None, None, True
                while pos < len(inner):
                    hl, = struct.unpack_from('<I', inner, pos)
                    ifl = parse_fields(inner[pos + 4:pos + 4 + hl])
                    dl, = struct.unpack_from('<I', inner, pos + 4 + hl)
                    if ifl['op'][0] == 7:
                        conns.setdefault(struct.unpack('<I', ifl['conn'])[0], (inner[pos + 4:pos + 4 + hl], inner[pos + 8 + hl:pos + 8 + hl + dl]))
                    elif ifl['op'][0] == 2:
                        c = struct.unpack('<I', ifl['conn'])[0]
                        t = struct.unpack('<II', ifl['time'])
                        per_conn[c].append((t, pos))
                        tmin, tmax = min(tmin or t, t), max(tmax or t, t)
                    pos += 8 + hl + dl
                chunk_pos = out.tell()
                out.write(struct.pack('<I', len(hdr)) + hdr + struct.pack('<I', len(data)) + data)
                for c, items in per_conn.items():
                    out.write(record([('ver', struct.pack('<I', 1)), ('conn', struct.pack('<I', c)), ('count', struct.pack('<I', len(items))),
                                      ('op', b'\x04')], b''.join(struct.pack('<III', t[0], t[1], p) for t, p in items)))
                    counts[c] += len(items)
                chunks.append((chunk_pos, tmin, tmax, {c: len(v) for c, v in per_conn.items()}))
                valid_end = end
            elif op in (4, 7, 2):                          # old index / connection records outside chunks: ignored (rebuilt)
                valid_end = end
            elif op == 6:
                valid_end = end
            else:
                break
        index_pos = out.tell()
        for c in sorted(conns):
            out.write(record([('op', b'\x07'), ('conn', struct.pack('<I', c)), ('topic', parse_fields(conns[c][0])['topic'])], conns[c][1]))
        for chunk_pos, tmin, tmax, per in chunks:
            out.write(record([('ver', struct.pack('<I', 1)), ('chunk_pos', struct.pack('<Q', chunk_pos)),
                              ('start_time', struct.pack('<II', *(tmin or (0, 0)))), ('end_time', struct.pack('<II', *(tmax or (0, 0)))),
                              ('count', struct.pack('<I', len(per))), ('op', b'\x06')],
                             b''.join(struct.pack('<II', c, n) for c, n in sorted(per.items()))))
        out.seek(len(MAGIC))
        out.write(record([('chunk_count', struct.pack('<I', len(chunks))), ('conn_count', struct.pack('<I', len(conns))),
                          ('index_pos', struct.pack('<Q', index_pos)), ('op', b'\x03')], b' ' * len(hdata)))
    topics = {parse_fields(h)['topic'].decode(): 0 for h, _ in conns.values()}
    for c, (h, _) in conns.items():
        topics[parse_fields(h)['topic'].decode()] += counts[c]
    print(f'{len(chunks)} chunks, {len(conns)} connections, {sum(counts.values())} messages, dropped tail {size - valid_end} bytes')
    for t, n in sorted(topics.items()):
        print(f'  {t}: {n}')


if __name__ == '__main__':
    main()
