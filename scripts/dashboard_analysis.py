"""Place dashboard uploads with live SAM frame and contact previews."""

import argparse
import json
import shutil
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import cv2

from shot_prototype.artifacts import atomic_write, digest_file, read_manifest, write_json
from shot_prototype.dataset import assert_held_out, clip_reference
from shot_prototype.extractor import ExtractionError
from shot_prototype.real import mesh_frame
from shot_prototype.space import ShotSpacePlacer, evaluate


class Preview:
    def __init__(self, directory):
        self.directory = directory
        self.contact_image = 'contact.jpg'

    def start_batch_clip(self, index):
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


def place(placer, folder, promoted):
    preview = Preview(folder)
    placer.extractor.analysis_observer = preview
    try:
        result = placer.score(folder / 'input.mp4', folder / 'placement.png', include_promoted=promoted)
    except (ExtractionError, cv2.error) as error:
        result = {'status': 'extraction_failure', 'error': str(error)}
    finally:
        placer.extractor.analysis_observer = None
    write_json(folder / 'placement.json', result)
    return result


def held_out(placer, bundle, manifest, destination):
    clips = read_manifest(manifest)
    references = [clip_reference(clip) for clip in clips]
    assert_held_out(references, placer.state['reserved'])
    signature = digest_file(bundle)
    previous = {}
    for file in destination.parent.glob('*/job.json'):
        job = json.loads(file.read_text())
        compatible = job.get('bundle_sha256') == signature
        if compatible and job['kind'] == 'placement' and job['status'] == 'complete':
            previous[digest_file(file.parent / 'input.mp4')] = file.parent
    entries = []
    for index, (clip, ref) in enumerate(zip(clips, references, strict=True)):
        digest = ref['sha256']
        folder = previous.get(digest)
        reused = folder is not None
        if not reused:
            folder = destination.parent / uuid5(NAMESPACE_URL, f'{signature}/{digest}').hex
            folder.mkdir(exist_ok=True)
        write_json(destination / 'progress.json', {'completed': index, 'total': len(clips),
                   'current_clip': clip.clip_id, 'active_id': folder.name})
        if reused:
            job = json.loads((folder / 'job.json').read_text())
            result = json.loads((folder / 'placement.json').read_text())
        else:
            job = {'kind': 'placement', 'name': clip.path.name, 'status': 'running'}
            write_json(folder / 'job.json', job)
            try:
                atomic_write(folder / 'input.mp4', lambda temp: shutil.copyfile(clip.path, temp))
                result = place(placer, folder, promoted=False)
            except Exception as error:
                write_json(folder / 'job.json', {**job, 'status': 'failed', 'error': str(error)})
                raise
        write_json(folder / 'job.json', {**job, 'name': job.get('name', clip.path.name), 'clip_id': clip.clip_id,
                   'review': clip.label, 'bundle_sha256': signature, 'status': 'complete'})
        entries.append({'clip_id': clip.clip_id, 'id': folder.name, 'reused': reused,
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
        evaluate(placer, read_manifest(args.manifest), args.output, before_clip=preview.start_batch_clip)
    elif args.manifest:
        held_out(placer, args.bundle, args.manifest, args.output)
    else:
        place(placer, args.output, promoted=True)


if __name__ == '__main__':
    main()
