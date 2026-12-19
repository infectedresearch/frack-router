"""Resolve routing prices from provider metadata without changing inference routes."""
import math
import re


def _name(value):
    value = re.sub(r'\s*\((?:Low|Medium|High)\)$', '', value)
    return re.sub(r'[^a-z0-9]', '', value.lower().removeprefix('fracktron - '))


def input_rate(raw, spec):
    provider = {'antigravity': 'google', 'xai_api': 'xai'}.get(spec.backend, spec.backend)
    model_id = spec.upstream_id
    if provider == 'openrouter' and '/' in model_id:
        provider, model_id = model_id.split('/', 1)
    models = raw.get(provider, {}).get('models', {})
    if spec.backend == 'antigravity':
        # Google reuses legacy IDs for newer models. Its current display name
        # is authoritative (e.g. 2.5 Flash aliases now serve 3.5 Flash Lite).
        named = [m for m in models.values() if _name(m.get('name', '')) == _name(spec.name)]
        model_id = re.sub(r'-(low|medium|high|tiered)$', '', model_id)
        model_id = {'gemini-3-flash': 'gemini-3-flash-preview'}.get(model_id, model_id)
        row = named[0] if len(named) == 1 else models.get(model_id, {})
    else:
        row = models.get(model_id, {})
    value = (row.get('cost') or {}).get('input')
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        return None
    return float(value)
