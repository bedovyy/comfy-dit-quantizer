"""Layer -> quant type resolution. Rules apply top to bottom, first match wins."""
from __future__ import annotations

import re

from .config import Config, ConfigError, Rule
from .quant_type import QuantContext, QuantType
from .quant_type import get as get_type


class Plan:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._rules = [(self._matcher(r), r) for r in cfg.rules]

    def _matcher(self, rule: Rule):
        if rule.regex:
            pats = [re.compile(p) for p in rule.match]
            return lambda layer: any(p.search(layer) for p in pats)
        return lambda layer: any(m in layer for m in rule.match)

    def in_scope(self, layer: str) -> bool:
        if any(s in layer for s in self.cfg.skip):
            return False
        return not self.cfg.scope or any(s in layer for s in self.cfg.scope)

    def resolve(self, layer: str) -> tuple[QuantType | None, QuantContext | None]:
        if not self.in_scope(layer):
            return None, None
        for match, rule in self._rules:
            if not match(layer):
                continue
            if rule.policy == "keep":
                return None, None
            if rule.policy == "error":
                raise ConfigError(f"layer {layer!r} matched a policy: error rule")
            return get_type(rule.policy), self.cfg.context(rule)

        if self.cfg.default == "error":
            raise ConfigError(f"layer {layer!r} matched no rule and default is error")
        if self.cfg.default == "keep":
            return None, None
        return get_type(self.cfg.default), self.cfg.context(
            Rule(("",), self.cfg.default)
        )
