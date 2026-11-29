"""Persist project-built Podman images before accepting task preparation."""
import json
import os
from pathlib import Path

from .common import ROOT, write_json
from .runtime import canonical_image_id, require_image_identity


def persist_images(run, client, references, guard):
    """Migrate exact image IDs into the project store, with storage accounting."""
    if os.environ.get('SWE_STUDY_CONTAINER_ENGINE') != 'podman-hpc':
        return []
    store = Path(os.environ['SQUASH_DIR']).resolve()
    if store != (ROOT / '.cache/podman/squash').resolve():
        raise ValueError('Image persistence requires the project squash store')
    catalog = store / 'overlay-images/images.json'
    records = []
    seen = set()
    for reference in references:
        image = client.images.get(reference)
        image_id = canonical_image_id(image.id)
        if image_id in seen:
            continue
        seen.add(image_id)
        saved = json.loads(catalog.read_text()) if catalog.exists() else []
        present = any(canonical_image_id(row['id']) == image_id for row in saved)
        if not present:
            size = image.attrs.get('Size')
            if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
                raise ValueError('Missing image size; cannot reserve migration storage')
            # Reserve the uncompressed size rather than assume a compression ratio.
            guard.check(size + 128 * 1024**2)
            run.command(['podman-hpc', '--squash-dir', str(store), 'migrate',
                         image_id.removeprefix('sha256:')], guard=guard, timeout=1800)
        saved = json.loads(catalog.read_text()) if catalog.exists() else []
        if not any(canonical_image_id(row['id']) == image_id for row in saved):
            raise RuntimeError('Migrated image is absent from the persistent catalog')
        require_image_identity(client.images.get(image_id).id, image_id,
                               'Image changed during persistence')
        guard.check()
        records.append({'image_id': image_id, 'store': str(store),
                        'already_persistent': present})
        write_json(run.path / 'image_persistence.json', {'images': records,
                   'scope': 'Exact IDs in persistent catalog; recheck API visibility on each new node'})
        run.event('image_persisted', **records[-1])
    return records
