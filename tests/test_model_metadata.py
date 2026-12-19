import httpx
import pytest
from frack_router.config import ModelSpec, CatalogSpec
from frack_router.catalog import CatalogManager, get_model
from frack_router.model_metadata import input_rate
from frack_router.auto_route import expand_tiers
from tests.conftest import make_settings


def test_google_variants_aliases_and_unknowns():
    raw = {'google': {'models': {
        'gemini-4-argon': {'name':'Gemini 4 Argon', 'cost':{'input':2}},
        'gemini-3.5-flash-lite': {'name':'Gemini 3.5 Flash Lite', 'cost':{'input':0.3}},
        'gemini-2.5-flash-lite': {'name':'Gemini 2.5 Flash Lite', 'cost':{'input':0.1}},
    }}}
    models = [ModelSpec('gemini-4-argon-'+level, 'Fracktron - Gemini 4 Argon ('+level.title()+')', 'antigravity', 'gemini-4-argon-'+level) for level in ('low','medium','high')]
    for model in models:
        assert input_rate(raw, model) == 2
    alias=ModelSpec('gemini-2.5-flash-lite','Fracktron - Gemini 3.5 Flash Lite','antigravity','gemini-2.5-flash-lite')
    assert input_rate(raw,alias)==0.3
    assert input_rate(raw,ModelSpec('unknown','unknown','antigravity','unknown')) is None
    ladder=expand_tiers({m.id for m in models},{m.id:input_rate(raw,m) for m in models})
    assert all(any(m.id in ids for _,ids in ladder) for m in models)


@pytest.mark.asyncio
async def test_static_alias_price_refresh_and_cache(tmp_path):
    spec=ModelSpec('alias','Alias','openrouter','google/gemini-2.5-pro')
    settings=make_settings(tmp_path,models=(spec,),catalog=CatalogSpec(provider_backends=(('openai','openai'),)))
    raw={'openai':{'models':{}},'google':{'models':{'gemini-2.5-pro':{'cost':{'input':1.25}}}}}
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _:httpx.Response(200,json=raw))) as client:
        manager=CatalogManager(settings,client)
        assert await manager.refresh()
        assert get_model(manager.snapshot,'alias').input_rate==1.25
        restored=CatalogManager(settings,client)
        assert restored.load_cache()
        assert get_model(restored.snapshot,'alias').input_rate==1.25
        assert get_model(restored.snapshot,'alias').backend=='openrouter'
