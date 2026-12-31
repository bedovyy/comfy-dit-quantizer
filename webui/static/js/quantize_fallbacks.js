/**
 * Policy capability queries, live PTQ fallback/advisory computation,
 * inline field fallback hints, and Shrinkage preset combobox menu.
 */
import { $, esc, state } from "./state.js";

export function policyCap(policy) {
  const caps = (state.schema && state.schema.format_capabilities) || {};
  return caps[policy] || null;
}

function _optInt(opts, key, defVal) {
  const raw = opts && opts[key];
  if (raw === undefined || raw === null || raw === "") return defVal;
  const n = Number.parseInt(raw, 10);
  return Number.isFinite(n) && n > 0 ? n : defVal;
}

export function policyFitGroupSize(policy, opts) {
  const cap = policyCap(policy);
  const spec = cap && cap.fit_group;
  if (!spec || typeof spec !== "object") return null;
  const o = opts || {};
  if (typeof spec.when === "string") {
    const active = Object.prototype.hasOwnProperty.call(o, spec.when)
      ? Boolean(o[spec.when])
      : Boolean(spec.when_default ?? true);
    return active ? Number(spec.size) : null;
  }
  if (typeof spec.opt === "string") return _optInt(o, spec.opt, Number(spec.default));
  return null;
}

export function policySupportsRefit(policy, opts) {
  const cap = policyCap(policy);
  if (!cap) return false;
  const spec = cap.refit_channel;
  if (typeof spec === "boolean") return spec;
  if (spec && typeof spec === "object" && typeof spec.when === "string") {
    const o = opts || {};
    return Object.prototype.hasOwnProperty.call(o, spec.when)
      ? Boolean(o[spec.when])
      : Boolean(spec.when_default ?? true);
  }
  return false;
}

export function policyBlockLimit(policy, opts) {
  const cap = policyCap(policy);
  if (!cap) return null;
  const spec = cap.block_limit;
  if (typeof spec === "number") return spec;
  if (spec && typeof spec === "object" && typeof spec.opt === "string") {
    return _optInt(opts || {}, spec.opt, Number(spec.default));
  }
  return null;
}

export function uniqueOrdered(arr) {
  return [...new Set(arr)];
}

export function computeConfigFallbacks(s) {
  const raw = s.raw || {};
  const special = new Set((state.schema && state.schema.special_policies) || ["keep", "drop", "error"]);
  const rules = Array.isArray(raw.rules) ? raw.rules : [];
  const entries = [];
  rules.forEach((r, idx) => {
    if (!r || typeof r !== "object") return;
    const pol = String(r.policy || "");
    if (!pol || special.has(pol) || !policyCap(pol)) return;
    entries.push({
      idx,
      policy: pol,
      algorithm: String(r.algorithm || s.effAlgo || "rtn"),
      options: (r.options && typeof r.options === "object") ? r.options : {},
    });
  });
  const defPol = String(raw.default || "keep");
  if (!special.has(defPol) && policyCap(defPol)) {
    entries.push({ idx: null, policy: defPol, algorithm: String(s.effAlgo || "rtn"), options: {} });
  }

  const ptqEntries = entries.filter((e) => e.algorithm !== "rtn");
  const rtnEntries = entries.filter((e) => e.algorithm === "rtn");
  const fitGroupPolicies = uniqueOrdered(ptqEntries.filter((e) => policyFitGroupSize(e.policy, e.options) !== null).map((e) => e.policy));
  const noFitGroupPolicies = uniqueOrdered(ptqEntries.filter((e) => policyFitGroupSize(e.policy, e.options) === null).map((e) => e.policy));
  const refitSupportedPolicies = uniqueOrdered(ptqEntries.filter((e) => policySupportsRefit(e.policy, e.options)).map((e) => e.policy));
  const refitUnsupportedPolicies = uniqueOrdered(ptqEntries.filter((e) => !policySupportsRefit(e.policy, e.options)).map((e) => e.policy));

  const advisories = [];
  const ignoredGs = entries
    .filter((e) => e.policy === "int8_tensorwise" && e.idx !== null && e.options.convrot === false && Object.prototype.hasOwnProperty.call(e.options, "convrot_groupsize"))
    .map((e) => e.idx);
  if (ignoredGs.length) {
    advisories.push({
      code: "convrot_groupsize_ignored",
      field: "rule_opt",
      rule_indices: ignoredGs,
      scope: ignoredGs.length === entries.length ? "all" : "partial",
      fallback: "ignored (convrot: false)",
      policies: ["int8_tensorwise"],
      message: `rule ${ignoredGs.map((i) => `#${i + 1}`).join(", ")} (int8_tensorwise): convrot_groupsize is ignored while convrot=false`,
    });
  }

  const ignored46 = entries
    .filter((e) => e.policy === "nvfp4" && e.idx !== null && e.options.scale_sweep === false && e.options.four_over_six === true)
    .map((e) => e.idx);
  if (ignored46.length) {
    advisories.push({
      code: "nvfp4_four_over_six_requires_sweep",
      field: "rule_opt",
      rule_indices: ignored46,
      scope: ignored46.length === entries.length ? "all" : "partial",
      fallback: "fallback: four_over_six=false (448)",
      policies: ["nvfp4"],
      message: `rule ${ignored46.map((i) => `#${i + 1}`).join(", ")} (nvfp4): four_over_six=true requires scale_sweep=true -> fallback: four_over_six=false (448)`,
    });
  }

  const cal = s.effCal || {};
  if (Boolean(cal.rtn_frozen) && !rtnEntries.length && ptqEntries.length) {
    advisories.push({
      code: "rtn_frozen_ignored",
      field: "rtn_frozen",
      scope: "all",
      fallback: "ignored (non-RTN)",
      policies: uniqueOrdered(ptqEntries.map((e) => e.policy)),
      message: "ptq.rtn_frozen=true only applies to algorithm=rtn (ignored for PTQ rules)",
    });
  }

  if (ptqEntries.length) {
    const ao = cal.actorder === "group" ? "group" : Boolean(cal.actorder);
    if (ao === "group" && noFitGroupPolicies.length) {
      advisories.push({
        code: "actorder_group_fallback",
        field: "actorder",
        scope: fitGroupPolicies.length ? "partial" : "all",
        fallback: fitGroupPolicies.length ? "partial fallback: true" : "fallback: true",
        policies: noFitGroupPolicies,
        message: fitGroupPolicies.length
          ? `ptq.actorder='group' -> group-preserving on ${fitGroupPolicies.join(", ")}; fallback: true (global) on ${noFitGroupPolicies.join(", ")}`
          : `ptq.actorder='group' -> fallback: true (global) on ${noFitGroupPolicies.join(", ")} (no active on-the-fly fit_group)`,
      });
    } else if (ao === true && fitGroupPolicies.length) {
      advisories.push({
        code: "actorder_disables_fit_group",
        field: "actorder",
        scope: noFitGroupPolicies.length ? "partial" : "all",
        fallback: "fit_group: off",
        policies: fitGroupPolicies,
        message: `ptq.actorder=true disables on-the-fly fit_group on ${fitGroupPolicies.join(", ")} (use actorder: 'group' to keep fit_group active)`,
      });
    }

    const refit = cal.refit_channel;
    if (refit && refit !== "false") {
      const refitLbl = refit === true ? "ls" : String(refit);
      if (refitUnsupportedPolicies.length) {
        advisories.push({
          code: "refit_channel_unsupported",
          field: "refit_channel",
          scope: refitSupportedPolicies.length ? "partial" : "all",
          fallback: refitSupportedPolicies.length ? "partial fallback: off" : "fallback: off",
          policies: refitUnsupportedPolicies,
          message: refitSupportedPolicies.length
            ? `ptq.refit_channel=${refitLbl} -> applied on ${refitSupportedPolicies.join(", ")}; fallback: off on ${refitUnsupportedPolicies.join(", ")}`
            : `ptq.refit_channel=${refitLbl} -> fallback: off (ignored on ${refitUnsupportedPolicies.join(", ")}: no per-channel scale)`,
        });
      }
    }

    const block = Number.parseInt(cal.block ?? 128, 10) || 128;
    const carry = Boolean(cal.carry ?? true);
    const ldlqEntries = ptqEntries.filter((e) => e.algorithm === "ldlq");
    const gptqEntries = ptqEntries.filter((e) => e.algorithm === "gptq" || e.algorithm === "gptaq");

    if (!carry && ldlqEntries.length) {
      advisories.push({
        code: "carry_ignored_ldlq",
        field: "carry",
        scope: gptqEntries.length ? "partial" : "all",
        fallback: "fallback: carry=true (ldlq)",
        policies: uniqueOrdered(ldlqEntries.map((e) => e.policy)),
        message: "ptq.carry=false is ignored by ldlq (LDLQ always propagates error globally)",
      });
    }
    if (!carry && gptqEntries.length) {
      const capped = [];
      for (const e of gptqEntries) {
        const lim = policyBlockLimit(e.policy, e.options);
        if (lim !== null && block > lim) capped.push([e.policy, lim]);
      }
      if (capped.length) {
        const capPols = uniqueOrdered(capped.map(([p]) => p));
        const minLim = Math.min(...capped.map(([, l]) => l));
        const limsStr = [...new Set(capped.map(([, l]) => l))].sort((a, b) => a - b).join("/");
        advisories.push({
          code: "block_capped",
          field: "block",
          scope: capped.length === gptqEntries.length ? "all" : "partial",
          fallback: `fallback: block=${minLim}`,
          policies: capPols,
          message: `ptq.block=${block} -> capped to ${limsStr} on ${capPols.join(", ")} (carry=false stays inside one scale group)`,
        });
      }
    }

    const tritonPols = [];
    let tritonReason = "";
    for (const e of ptqEntries) {
      const fg = ao === true ? null : policyFitGroupSize(e.policy, e.options);
      if (fg !== null) {
        if (fg > 128) {
          tritonPols.push(e.policy);
          if (!tritonReason) tritonReason = `group_size=${fg} > 128`;
        }
      } else {
        const lim = policyBlockLimit(e.policy, e.options);
        const effB = (!carry && (e.algorithm === "gptq" || e.algorithm === "gptaq") && lim !== null)
          ? Math.min(block, lim) : block;
        if (effB > 128) {
          tritonPols.push(e.policy);
          if (!tritonReason) tritonReason = `ptq.block=${effB} > 128`;
        }
      }
    }
    if (tritonPols.length) {
      const uPols = uniqueOrdered(tritonPols);
      advisories.push({
        code: "block_triton_fallback",
        field: "block",
        scope: uPols.length === ptqEntries.length ? "all" : "partial",
        fallback: "fallback: PyTorch loop",
        policies: uPols,
        message: `${tritonReason} exceeds fused Triton kernel limit (<=128) on ${uPols.join(", ")} -> fallback: PyTorch column loop (slower)`,
      });
    }

    const gptaqEntries = ptqEntries.filter((e) => e.algorithm === "gptaq");
    if (gptaqEntries.length) {
      const alpha = cal.alpha === undefined || cal.alpha === null || cal.alpha === "" ? 0.25 : Number(cal.alpha);
      if (Number.isFinite(alpha) && alpha === 0) {
        advisories.push({
          code: "gptaq_alpha_zero",
          field: "gptaq",
          scope: gptaqEntries.length === ptqEntries.length ? "all" : "partial",
          fallback: "fallback: gptq",
          policies: uniqueOrdered(gptaqEntries.map((e) => e.policy)),
          message: "gptaq.alpha=0.0 skips asymmetric target shift -> fallback: plain GPTQ",
        });
      }
    }
  }

  return {
    ptqEntries,
    fitGroupPolicies,
    noFitGroupPolicies,
    refitSupportedPolicies,
    refitUnsupportedPolicies,
    advisories,
  };
}

export const SHRINKAGE_PRESETS = [
  { value: "", label: "0.0", tag: "off (default)" },
  { value: "0.05", label: "0.05", tag: "light" },
  { value: "0.1", label: "0.1", tag: "moderate" },
  { value: "0.15", label: "0.15", tag: "4-bit / OOD" },
  { value: "0.2", label: "0.2", tag: "heavy" },
  { value: "auto", label: "auto", tag: "OAS per-block" },
];

export function renderShrinkageMenu(onPick) {
  const menu = $("cfgShrinkageMenu");
  const inp = $("cfgShrinkage");
  if (!menu || !inp) return;
  const cur = (inp.value || "").trim().toLowerCase();
  const isZero = cur === "" || cur === "0" || cur === "0.0";
  const curNum = !isZero && cur !== "auto" ? parseFloat(cur) : NaN;
  menu.innerHTML = SHRINKAGE_PRESETS.map((it) => {
    let active = false;
    if (it.value === "") active = isZero;
    else if (it.value === "auto") active = cur === "auto";
    else if (Number.isFinite(curNum)) active = Math.abs(curNum - parseFloat(it.value)) < 1e-9;
    return `<button type="button" class="combo-opt${active ? " active" : ""}" data-sh-pick="${esc(it.value)}">` +
      `<span>${esc(it.label)}</span><span class="hint">${esc(it.tag)}</span></button>`;
  }).join("");
  menu.querySelectorAll("[data-sh-pick]").forEach((btn) => {
    btn.addEventListener("click", () => {
      inp.value = btn.dataset.shPick;
      menu.classList.add("hidden");
      if (onPick) onPick(btn.dataset.shPick);
    });
  });
}

function _setFieldFb(fbEl, text, title, cls = "field-fb") {
  if (!fbEl) return;
  if (!text) {
    fbEl.className = "field-fb hidden";
    fbEl.textContent = "";
    fbEl.title = "";
    return;
  }
  fbEl.textContent = text;
  fbEl.title = title || text;
  fbEl.className = cls;
}

export function renderConfigFallbacks(s) {
  const fb = computeConfigFallbacks(s);
  const aoSel = $("cfgActorder");
  const aoFb = $("cfgActorderFb");
  const shEl = $("cfgShrinkage");
  const shBtn = $("cfgShrinkageDropBtn");
  const shFb = $("cfgShrinkageFb");
  const refSel = $("cfgRefit");
  const refFb = $("cfgRefitFb");
  const blkEl = $("cfgBlock");
  const blkFb = $("cfgBlockCarryFb");
  const gptaqFb = $("cfgGptaqFb");
  const banner = $("qCfgFallbackBox");

  for (const el of [aoSel, shEl, refSel, blkEl]) {
    if (el) el.classList.remove("field-has-fb");
  }

  if (s.needsCal && s.isPtq && aoSel && aoFb) {
    const optGroup = [...aoSel.options].find((o) => o.value === "group");
    if (optGroup) {
      if (fb.ptqEntries.length && !fb.fitGroupPolicies.length) {
        optGroup.textContent = "group (fallback: true)";
        optGroup.disabled = aoSel.value !== "group";
      } else if (fb.fitGroupPolicies.length && fb.noFitGroupPolicies.length) {
        optGroup.textContent = "group (fit + fallback: true)";
        optGroup.disabled = false;
      } else {
        optGroup.textContent = "group (group-preserving + fit)";
        optGroup.disabled = false;
      }
    }
    const aoAdv = fb.advisories.find((a) => a.field === "actorder");
    if (aoAdv) {
      const txt = aoAdv.code === "actorder_group_fallback"
        ? `${aoAdv.fallback} (${aoAdv.policies.join(", ")})`
        : `${aoAdv.fallback} (${aoAdv.policies.join(", ")} · use group)`;
      _setFieldFb(aoFb, txt, aoAdv.message);
      aoSel.classList.add("field-has-fb");
    } else {
      _setFieldFb(aoFb, "");
    }
  } else {
    _setFieldFb(aoFb, "");
  }

  if (s.needsCal && s.isPtq && shEl && shFb) {
    const isDiagGlobal = s.effMode === "global"
      && String(s.effCal.hessian_block ?? "").trim().toLowerCase() === "diag";
    shEl.disabled = isDiagGlobal;
    if (shBtn) shBtn.disabled = isDiagGlobal;
    if (isDiagGlobal) {
      $("cfgShrinkageMenu")?.classList.add("hidden");
      _setFieldFb(
        shFb,
        "disabled on diag (0 off-diagonal)",
        "DiagHessian has zero off-diagonal entries, so hessian_shrinkage is ignored.",
        "field-fb muted"
      );
    } else {
      _setFieldFb(shFb, "");
    }
  } else {
    if (shEl) shEl.disabled = false;
    if (shBtn) shBtn.disabled = false;
    _setFieldFb(shFb, "");
  }

  if (s.needsCal && s.isPtq && refSel && refFb) {
    const noRefitSupport = fb.ptqEntries.length > 0 && fb.refitSupportedPolicies.length === 0;
    const optOff = [...refSel.options].find((o) => o.value === "false");
    if (optOff) optOff.textContent = noRefitSupport ? "off (unsupported · fallback: off)" : "off";
    const refAdv = fb.advisories.find((a) => a.field === "refit_channel");
    if (noRefitSupport && refSel.value === "false") {
      refSel.disabled = true;
      _setFieldFb(
        refFb,
        `fallback: off (${fb.refitUnsupportedPolicies.join(", ")})`,
        `refit_channel requires per-channel scale (not supported on ${fb.refitUnsupportedPolicies.join(", ")})`,
        "field-fb muted"
      );
    } else {
      refSel.disabled = false;
      if (refAdv) {
        _setFieldFb(refFb, `${refAdv.fallback} (${refAdv.policies.join(", ")})`, refAdv.message);
        refSel.classList.add("field-has-fb");
      } else {
        _setFieldFb(refFb, "");
      }
    }
  } else {
    _setFieldFb(refFb, "");
  }

  if (s.needsCal && s.isPtq && blkFb) {
    const blkAdvs = fb.advisories.filter((a) => a.field === "block" || a.field === "carry");
    if (blkAdvs.length) {
      _setFieldFb(blkFb, blkAdvs.map((a) => a.fallback).join(" · "), blkAdvs.map((a) => a.message).join("\n"));
      if (blkEl && blkAdvs.some((a) => a.field === "block")) blkEl.classList.add("field-has-fb");
    } else {
      _setFieldFb(blkFb, "");
    }
  } else {
    _setFieldFb(blkFb, "");
  }

  if (s.needsCal && s.isGptaq && gptaqFb) {
    const gAdv = fb.advisories.find((a) => a.field === "gptaq");
    _setFieldFb(gptaqFb, gAdv ? `${gAdv.fallback} (alpha=0 skips shift)` : "", gAdv ? gAdv.message : "");
  } else {
    _setFieldFb(gptaqFb, "");
  }

  if (banner) {
    if (fb.advisories.length) {
      banner.classList.remove("hidden");
      banner.innerHTML =
        `<div class="fb-head">⚠ Active fallbacks (${fb.advisories.length})</div>` +
        `<ul>` + fb.advisories.map((a) => `<li>${esc(a.message)}</li>`).join("") + `</ul>`;
    } else {
      banner.classList.add("hidden");
      banner.innerHTML = "";
    }
  }
  return fb;
}
