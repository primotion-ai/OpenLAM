"""Strict original-frame RGB readers. No temporal resampling or cross-episode pairs."""
from pathlib import Path
import io
import numpy as np


def source_stat(path):
    s = Path(path).stat()
    return dict(size=s.st_size, mtime_ns=s.st_mtime_ns, ctime_ns=s.st_ctime_ns)


def frames(record, limit=None):
    from data_rt import raw_path
    path = raw_path(record)
    n = int(record['length'])
    if limit is not None:
        n = min(n, limit)
    if n < 2:
        raise ValueError('Episode must contain at least two frames')
    kind = record['format']
    if kind == 'video':
        yield from video_frames(record, n)
    elif kind in ('hdf5_jpeg', 'hdf5_rgb'):
        import h5py
        from PIL import Image
        with h5py.File(path, 'r') as handle:
            data = handle[record['image_key']]
            offset = int(record.get('start_frame', 0))
            if len(data) < offset + n:
                raise ValueError(f'Truncated HDF5: {path}')
            for idx in range(offset, offset + n):
                value = data[idx]
                if kind == 'hdf5_jpeg':
                    from official_image_codec import decode_image_bit
                    rgb = decode_image_bit(value)
                else:
                    rgb = np.asarray(value)
                    if record.get('color_order', 'RGB') == 'BGR':
                        rgb = rgb[..., ::-1].copy()
                if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
                    raise ValueError(f'Invalid RGB at {path}:{idx}')
                yield rgb
    else:
        raise ValueError(f'Unsupported original-frame format: {kind}')


def video_frames(record, n):
    import av
    start = float(record.get('start_seconds', 0.0))
    fps = float(record['fps'])
    if fps <= 0 or start < 0:
        raise ValueError('Invalid frame rate or episode offset')
    count = 0
    # LeRobot v3 episodes share video shards; seek to the preceding keyframe,
    # then check every presentation timestamp against the episode frame grid.
    with av.open(record['path']) as container:
        stream = container.streams.video[0]
        stream.thread_type = 'AUTO'
        stream.codec_context.thread_count = 2
        if start > 0:
            container.seek(int(start / stream.time_base), stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError(f'Missing video timestamps: {record["path"]}')
            t = float(frame.pts * frame.time_base)
            if t < start - 0.25 / fps:
                continue
            expected = start + count / fps
            if abs(t - expected) > 0.25 / fps:
                raise ValueError(f'Noncontiguous/shifted frames: {t=} {expected=} {record["path"]}')
            yield frame.to_ndarray(format='rgb24')
            count += 1
            if count == n:
                return
    raise ValueError(f'Truncated video: expected {n}, decoded {count}: {record["path"]}')


