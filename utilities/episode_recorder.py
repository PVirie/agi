import pickle
import os
import struct
import zlib
import numbers
import logging


# Each row is framed as MAGIC | payload length | crc32(payload) | pickled row, so a damaged row (a flipped bit,
# or a write cut short by a killed run) is detected and skipped instead of being read back as wrong values.
# Files written before framing are bare pickle streams; the reader still accepts those rows (no checksum).
RECORD_MAGIC = b"\xabROW"  # 0xab is not a pickle opcode, so a legacy pickle running into a frame fails instead of absorbing it
_RECORD_HEADER = struct.Struct("<4sII")
_LEGACY_LEAD = b"\x80"  # pickle PROTO opcode, the first byte of every legacy row
_DAMAGED = object()


def encode_row(row):
    payload = pickle.dumps(row, protocol=4)
    return _RECORD_HEADER.pack(RECORD_MAGIC, len(payload), zlib.crc32(payload)) + payload


class PickleRowWriter:
    def __init__(self, file_obj):
        # Expects a file opened in 'ab' or 'wb' mode
        self.file = file_obj
        
    def writerow(self, row):
        self.file.write(encode_row(row))

    def writerows(self, rows):
        # one write call keeps the window for a partially written batch small
        self.file.write(b"".join(encode_row(row) for row in rows))


class PickleRowReader:
    def __init__(self, file_obj):
        # Expects a seekable file opened in 'rb' mode
        self.file = file_obj
        self.skipped = 0 # damaged records skipped so far
        self.truncated_tail = False # the file ends with an unreadable record

    def __iter__(self):
        return self

    def __next__(self):
        # At end of file we raise StopIteration, but we DO NOT close the file here.
        # The external user is responsible for closing it.
        while True:
            start = self.file.tell()
            row = self._read_record()
            if row is not _DAMAGED:
                return row
            if not self._seek_next_frame(start + 1):
                self.truncated_tail = True
                logging.warning(f"{getattr(self.file, 'name', 'stream')}: unreadable record at byte {start} runs to the end of the file, ignoring it")
                raise StopIteration
            self.skipped += 1
            logging.warning(f"{getattr(self.file, 'name', 'stream')}: skipped damaged record at bytes {start}-{self.file.tell()}")

    def _read_record(self):
        start = self.file.tell()
        lead = self.file.read(1)
        if not lead:
            raise StopIteration
        self.file.seek(start)
        if lead == _LEGACY_LEAD:
            try:
                return pickle.load(self.file)
            except Exception:
                return _DAMAGED
        header = self.file.read(_RECORD_HEADER.size)
        if len(header) == _RECORD_HEADER.size:
            magic, length, crc = _RECORD_HEADER.unpack(header)
            if magic == RECORD_MAGIC:
                payload = self.file.read(length)
                if len(payload) == length and zlib.crc32(payload) == crc:
                    return pickle.loads(payload)
        return _DAMAGED

    def _seek_next_frame(self, position):
        """Seek to the next RECORD_MAGIC at or after position; False if there is none."""
        self.file.seek(position)
        carry = b""
        while True:
            chunk = self.file.read(1 << 20)
            if not chunk:
                return False
            buffer = carry + chunk
            k = buffer.find(RECORD_MAGIC)
            if k >= 0:
                self.file.seek(self.file.tell() - len(buffer) + k)
                return True
            carry = buffer[-(len(RECORD_MAGIC) - 1):]
        

def writer(file_obj):
    return PickleRowWriter(file_obj)


def reader(file_obj):
    return PickleRowReader(file_obj)


# header spec: the column records increments and the file stores their running sum
CUMSUM = "cumsum"


def prefixed_headers(prefixes, columns):
    """Headers "{prefix}/{name}" for every prefix (e.g. game id) and column; a column is a name or a (name, spec) tuple."""
    columns = [c if isinstance(c, tuple) else (c, None) for c in columns]
    return [(f"{prefix}/{name}", spec) for prefix in prefixes for name, spec in columns]



class Episode_Recorder:

    def __init__(self, record_statistic_dir, headers):
        """headers: column names, or (name, spec) tuples. spec "cumsum" records the running sum of the column,
        continued from the last value in an existing file, so counters like env_steps survive a resumed run."""
        self.record_statistic_dir = record_statistic_dir
        if record_statistic_dir is not None:
            os.makedirs(record_statistic_dir, exist_ok=True)

        self.headers = [h[0] if isinstance(h, tuple) else h for h in headers]
        self.specs = [h[1] if isinstance(h, tuple) else None for h in headers]
        self.cumsums = [0 if spec == "cumsum" else None for spec in self.specs]

        stat_file_name = os.path.join(self.record_statistic_dir, f"episode_statistics.csv")
        if not os.path.exists(stat_file_name):
            with open(stat_file_name, mode='wb') as stat_file:
                w = writer(stat_file)
                w.writerow(self.headers)
        elif any(spec == "cumsum" for spec in self.specs):
            with open(stat_file_name, mode='rb') as stat_file:
                r = reader(stat_file)
                next(r, None)
                for row in r:
                    for i, value in enumerate(row[:len(self.cumsums)]):
                        # numeric check: a damaged legacy row can carry a non-number here
                        if self.cumsums[i] is not None and isinstance(value, numbers.Real):
                            self.cumsums[i] = value

        self.rows = []
    

    def record(self, row):
        if self.record_statistic_dir is None:
            return
        # Update last row values with the new row values, then append a copy of the last row values to rows
        last_row_values = []
        for i in range(len(row)):
            if row[i] is not None:
                if i < len(self.cumsums) and self.cumsums[i] is not None:
                    self.cumsums[i] += row[i]
                    last_row_values.append(self.cumsums[i])
                else:
                    last_row_values.append(row[i])
            else:
                last_row_values.append("")
        self.rows.append(last_row_values)

        
    def write(self):
        if self.record_statistic_dir is None:
            return
        
        stat_file_name = os.path.join(self.record_statistic_dir, f"episode_statistics.csv")
        with open(stat_file_name, mode='ab') as stat_file:
            w = writer(stat_file)
            w.writerows(self.rows)
            stat_file.flush()
            os.fsync(stat_file.fileno())
        self.rows = []