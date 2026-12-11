"""Place dashboard uploads with live SAM frame and contact previews."""

import argparse
import shutil
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import cv2

from shot_prototype.artifacts import atomic_write, digest_file, read_json, read_manifest, write_json
from shot_prototype.dataset import assert_held_out, clip_reference
from shot_prototype.extractor import ExtractionError
from shot_prototype.real import mesh_frame
from shot_prototype.space import ShotSpacePlacer, evaluate


class Preview:
    def __init__(self, directory):
        self.directory = directory
        self.contact_image = 'contact.jpg'
        self.current_index = 0

    def start_batch_clip(self, index):
        self.current_index = index
        self.contact_image = f'pose/{index:06}.jpg'
        self.stage('Tracking the hitter')

    def stage(self, stage, **values):
        write_json(self.directory / 'analysis.json', {'stage': stage, **values})

    def image(self, frame, name):
        height, width = frame.shape[:2]
        ratio = min(1, 640 / max(height, width))
        image = cv2.resize(frame, (round(width * ratio), round(height * ratio)), interpolation=cv2.INTER_AREA)
        ok, blob = cv2.imencode('.jpg', image)
        if ok:
            atomic_write(self.directory / name, lambda path: path.write_bytes(blob.tobytes()))

    def frame(self, count, total, sample, predictions, faces):
        if count != 1 and count != total and count % 3:
            return
        frame = sample.frame.copy()
        for pose in predictions or ():
            try:
                frame = mesh_frame(frame, pose, faces)
            except ExtractionError:
                continue
        self.image(frame, 'live.jpg')
        self.stage('SAM 3D Body · candidate poses', completed=count, total=total,
                   frame=sample.number, image='live.jpg')

    def contact(self, analysis, faces):
        index = analysis.phases[2]
        sample = analysis.samples[index]
        try:
            image = mesh_frame(sample.frame, analysis.poses[index], faces)
        except ExtractionError:
            self.stage('Extracting DINOv3 features')
            return
        self.image(image, self.contact_image)
        self.stage('Extracting DINOv3 features and placing the shot', frame=sample.number, image=self.contact_image)


def save_telemetry(placer, result, target_json, frames_dir, url_prefix):
    raw = getattr(placer.extractor, 'last_telemetry', None)
    placer.extractor.last_telemetry = None
    if not raw:
        return
    analysis = raw.pop('analysis', None)
    if analysis is not None:
        for frame_entry in raw['frames']:
            pos = frame_entry['sample_pos']
            idx = frame_entry['sample_index']
            frame = analysis.samples[idx].frame
            height, width = frame.shape[:2]
            ratio = min(1, 640 / max(height, width))
            resized = (cv2.resize(frame, (round(width * ratio), round(height * ratio)),
                                  interpolation=cv2.INTER_AREA) if ratio < 1 else frame)
            ok, blob = cv2.imencode('.jpg', resized, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
            if ok:
                name = f'{pos:02d}.jpg'
                atomic_write(frames_dir / name, lambda path: path.write_bytes(blob.tobytes()))
                frame_entry['frame_image'] = f'{url_prefix}/{name}'
    if result.get('status') == 'ok':
        cosines = result.get('centroid_cosine_similarities', {})
        good_cos = cosines.get('good')
        not_good_cos = cosines.get('not_good')
        raw['classification_rationale'] = {
            'region': result.get('region'),
            'class_probabilities': result.get('class_probabilities'),
            'not_good_probability_threshold': result.get('not_good_probability_threshold'),
            'centroid_cosine_similarities': cosines,
            'centroid_margin': (round(float(good_cos - not_good_cos), 4)
                                if good_cos is not None and not_good_cos is not None else None),
            'ood_distance': result.get('ood_distance'),
            'ood_threshold': result.get('ood_threshold'),
            'ood_k': result.get('ood_k'),
            'neighbors': [{k: v for k, v in n.items() if k != 'path'} for n in result.get('neighbors', ())],
        }
    write_json(target_json, raw)


def place(placer, folder, promoted):
    preview = Preview(folder)
    placer.extractor.analysis_observer = preview
    placer.extractor.collect_telemetry = True
    placer.extractor.last_telemetry = None
    try:
        result = placer.score(folder / 'input.mp4', folder / 'placement.png', include_promoted=promoted)
        save_telemetry(
            placer, result, folder / 'telemetry.json', folder / 'frames', f'/api/jobs/{folder.name}/frames'
        )
    except (ExtractionError, OSError, cv2.error) as error:
        result = {'status': 'extraction_failure', 'error': str(error)}
    finally:
        placer.extractor.analysis_observer = None
        placer.extractor.last_telemetry = None
    write_json(folder / 'placement.json', result)
    return result


def held_out(placer, bundle, manifest, destination):
    clips = read_manifest(manifest)
    references = [clip_reference(clip) for clip in clips]
    assert_held_out(references, placer.state['reserved'])
    signature = digest_file(bundle)
    previous = {}
    for file in destination.parent.glob('*/job.json'):
        try:
            job = read_json(file)
            if (job['bundle_sha256'], job['kind'], job['status']) != (signature, 'placement', 'complete'):
                continue
            result = read_json(file.parent / 'placement.json')
            if result['status'] not in ('ok', 'extraction_failure'):
                continue
            previous[digest_file(file.parent / 'input.mp4')] = (file.parent, job, result)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    entries = []
    for index, (clip, ref) in enumerate(zip(clips, references, strict=True)):
        digest = ref['sha256']
        saved = previous.get(digest)
        if saved is None:
            folder = destination.parent / uuid5(NAMESPACE_URL, f'{signature}/{digest or clip.clip_id}').hex
            folder.mkdir(exist_ok=True)
        else:
            folder, job, result = saved
        write_json(destination / 'progress.json', {'completed': index, 'total': len(clips),
                   'current_clip': clip.clip_id, 'active_id': folder.name})
        if saved is None:
            job = {'kind': 'placement', 'name': clip.path.name, 'status': 'running'}
            write_json(folder / 'job.json', job)
            try:
                atomic_write(folder / 'input.mp4', lambda temp: shutil.copyfile(clip.path, temp))
            except OSError as error:
                result = {'status': 'extraction_failure', 'error': str(error)}
                write_json(folder / 'placement.json', result)
            else:
                try:
                    result = place(placer, folder, promoted=False)
                except Exception as error:
                    write_json(folder / 'job.json', {**job, 'status': 'failed', 'error': str(error)})
                    raise
        write_json(folder / 'job.json', {**job, 'name': job.get('name', clip.path.name), 'clip_id': clip.clip_id,
                   'review': clip.label, 'bundle_sha256': signature, 'status': 'complete'})
        entries.append({'clip_id': clip.clip_id, 'id': folder.name, 'reused': saved is not None,
                        'region': result.get('region', result['status'])})
    write_json(destination / 'held-out.json', {'clips': entries, 'bundle_sha256': signature})
    write_json(destination / 'progress.json', {'completed': len(entries), 'total': len(clips)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--evaluate', action='store_true')
    args = parser.parse_args()
    placer = ShotSpacePlacer(args.bundle)
    if placer.state["backend"] != "real":
        parser.error("Court Lab requires a real-video model bundle")
    if args.evaluate:
        if not args.manifest:
            parser.error('--evaluate requires a manifest')
        preview = Preview(args.output)
        placer.extractor.analysis_observer = preview
        placer.extractor.collect_telemetry = True
        score_fn = placer.score

        def score_and_save(path, plot_path, include_promoted=False, hitter_roi=None):
            placer.extractor.last_telemetry = None
            result = score_fn(path, plot_path, include_promoted=include_promoted, hitter_roi=hitter_roi)
            idx = preview.current_index
            save_telemetry(
                placer, result,
                args.output / 'telemetry' / f'{idx:06}.json',
                args.output / 'frames' / f'{idx:06}',
                f'/api/jobs/{args.output.name}/frames/{idx:06}',
            )
            return result

        placer.score = score_and_save
        evaluate(placer, read_manifest(args.manifest), args.output, before_clip=preview.start_batch_clip)
    elif args.manifest:
        held_out(placer, args.bundle, args.manifest, args.output)
    else:
        place(placer, args.output, promoted=True)


if __name__ == '__main__':
    main()
