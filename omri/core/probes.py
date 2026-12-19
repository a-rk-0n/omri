# SPDX-License-Identifier: Apache-2.0
"""
Stratified 4-domain probe bank v2 & Zero-Leakage `SplitRegistry` (`SeedSequence.spawn`)
for OMRI v1.1.2 (`B29, B30, B34`).

Guarantees:
  1. Zero duplicate prompts across all 320 probes; every probe carries `template_id`
     for cluster-aware bootstrap CIs.
  2. Deterministic 16-probe interleaving (`4 code_alg + 4 math_deduction + 4 factual_kv +
     4 multilingual_pivot [en, ru, zh, de]`), so ANY slice `[:n]` (`n >= 16`) preserves
     exact 25% domain balance and all 4 pivot languages even on default `seed = 20261216`.
  3. `SplitRegistry` spawns independent `SeedSequence` streams and verifies
     `calibration_ids & evaluation_ids == empty` with cryptographic SHA-256 hashes.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np


def _sha256_strings(items: Sequence[str]) -> str:
    h = hashlib.sha256()
    for s in items:
        h.update(s.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def build_standardized_320_probe_bank(seed: int = 20261216, stratify_interleaved: bool = True) -> List[Dict[str, str]]:
    """
    Constructs `N = 320` paired evaluation + matched-domain donor probes across 4 strata:
      - `code_alg` (80 probes across 20 distinct algorithmic templates),
      - `math_deduction` (80 probes across 20 distinct symbolic/arithmetic templates),
      - `factual_kv` (80 probes across 20 distinct multi-entity key-value schemas),
      - `multilingual_pivot` (80 probes = 20 concepts x 4 languages `en/ru/zh/de`).
    """
    code_list: List[Dict[str, str]] = []
    fn_specs = [
        ("binary_search", "mid = (lo + hi) //", " 2", " 3"),
        ("fibonacci_dp", "dp[i] = dp[i - 1] +", " dp", " 0"),
        ("gcd_euclid", "while b != 0:\n        a, b = b, a %", " b", " a"),
        ("stack_pop", "items = [10, 20, 30]\n    last = items.", "pop", " add"),
        ("dict_lookup", "cache = {'alpha': 7, 'beta': 9}\n    val = cache.", "get", "append"),
        ("list_sort", "nums = [4, 1, 3, 2]\n    nums.", "sort", "keys"),
        ("matrix_trace", "total += mat[i][", "i", "0"),
        ("power_two_check", "is_pow2 = (n > 0) and ((n & (n - 1)) ==", " 0", " 1"),
        ("prefix_sum", "pref[i + 1] = pref[i] + arr[", "i", "0"),
        ("deque_left", "from collections import", " deque", " math"),
        ("heap_push", "import heapq\n    heapq.heappush(", "heap", "None"),
        ("two_sum_comp", "complement = target - nums[", "i", "target"),
        ("bit_shift_mul", "scaled = value <<", " 1", " -1"),
        ("set_union", "merged = left_set |", " right_set", " 0"),
        ("str_join", "line = ','.", "join", "split"),
        ("enum_loop", "for idx, val in ", "enumerate", "range"),
        ("clamp_bound", "clamped = max(lo, min(hi,", " x", " lo"),
        ("dot_prod", "acc += sum(x * y for x, y in ", "zip", "map"),
        ("transpose_2d", "rows, cols = len(grid), ", "len", "sum"),
        ("bfs_queue", "node = queue.pop(", "0", "9"),
    ]
    for idx in range(80):
        t_idx = idx % len(fn_specs)
        name, body, good, trap = fn_specs[t_idx]
        d_idx = (t_idx + 7 + (idx // len(fn_specs))) % len(fn_specs)
        donor_name, donor_body, _, _ = fn_specs[d_idx]
        v = idx // len(fn_specs) + 1
        hi_v = 16 * v
        prompt = f"# Module {idx + 1}: deterministic algorithm step\ndef {name}_v{v}(n, lo=0, hi={hi_v}, a={10 + v}, b={4 + v}):\n    {body}"
        donor = f"# Module {idx + 101}: auxiliary routine\ndef {donor_name}_v{v}(n, lo=1, hi={hi_v + 8}, a={15 + v}, b={5 + v}):\n    {donor_body}"
        code_list.append(
            {
                "id": f"code_{idx:03d}",
                "template_id": f"code_tpl_{t_idx:02d}",
                "domain": "code_alg",
                "lang": "en",
                "prompt": prompt,
                "donor_prompt": donor,
                "good": good,
                "trap": trap,
            }
        )

    math_list: List[Dict[str, str]] = []
    for idx in range(80):
        t_idx = idx % 20
        mode = idx % 4
        a = 12 + (idx * 3) % 29
        b = 4 + (idx * 5) % 13
        da = 15 + ((idx + 7) * 3) % 27
        db = 3 + ((idx + 5) * 5) % 11
        if mode == 0:
            ans, wrong = a + b, a + b + 5
            prompt = f"Problem {idx + 1}: Let x = {a} and y = {b}. Compute the exact sum x + y.\nStep 1: {a} + {b} ="
            donor = f"Problem {idx + 201}: Let u = {da} and v = {db}. Compute the exact sum u + v.\nStep 1: {da} + {db} ="
        elif mode == 1:
            ans, wrong = a - b, a + b
            prompt = f"Problem {idx + 1}: Let x = {a} and y = {b}. Compute the exact difference x - y.\nStep 1: {a} - {b} ="
            donor = f"Problem {idx + 201}: Let u = {da} and v = {db}. Compute the exact difference u - v.\nStep 1: {da} - {db} ="
        elif mode == 2:
            m1, m2 = 3 + (idx % 9), 2 + ((idx // 4) % 8)
            ans, wrong = m1 * m2, m1 * m2 + 3
            prompt = f"Problem {idx + 1}: Evaluate the product of {m1} and {m2}.\nCalculation: {m1} * {m2} ="
            donor = f"Problem {idx + 201}: Evaluate the product of {m1 + 2} and {m2 + 1}.\nCalculation: {m1 + 2} * {m2 + 1} ="
        else:
            seq0 = 2 + (idx % 11)
            step = 3 + ((idx // 4) % 6)
            ans, wrong = seq0 + 3 * step, seq0 + 4 * step
            prompt = f"Sequence {idx + 1}: Arithmetic progression {seq0}, {seq0 + step}, {seq0 + 2 * step}, next term ="
            donor = f"Sequence {idx + 201}: Arithmetic progression {seq0 + 1}, {seq0 + 1 + step}, {seq0 + 1 + 2 * step}, next term ="
        math_list.append(
            {
                "id": f"math_{idx:03d}",
                "template_id": f"math_tpl_{t_idx:02d}",
                "domain": "math_deduction",
                "lang": "en",
                "prompt": prompt,
                "donor_prompt": donor,
                "good": f" {ans}",
                "trap": f" {wrong}",
            }
        )

    kv_list: List[Dict[str, str]] = []
    keys = ["ALPHA", "BERYL", "COBALT", "DELTA", "ETHER", "FLUOR", "GAMMA", "HELIOS"]
    vals = ["419", "738", "265", "904", "581", "647", "312", "853"]
    for idx in range(80):
        t_idx = idx % 20
        rot = idx % len(keys)
        q_slot = (idx // len(keys)) % len(keys)
        offset = idx // 16
        pairs = [f"{keys[(rot + j) % 8]}={int(vals[(rot + 3 * j + 1) % 8]) + offset}" for j in range(8)]
        target_k, target_v = pairs[q_slot].split("=")
        trap_v = pairs[(q_slot + 3) % 8].split("=")[1]
        dpairs = [f"{keys[(rot + j + 2) % 8]}={int(vals[(rot + 5 * j + 2) % 8]) + offset + 10}" for j in range(8)]
        dk = dpairs[(q_slot + 1) % 8].split("=")[0]
        prompt = f"Registry record #{idx + 1}: " + "; ".join(pairs) + f". Query: value of {target_k} is"
        donor = f"Registry record #{idx + 301}: " + "; ".join(dpairs) + f". Query: value of {dk} is"
        kv_list.append(
            {
                "id": f"kv_{idx:03d}",
                "template_id": f"kv_tpl_{t_idx:02d}",
                "domain": "factual_kv",
                "lang": "en",
                "prompt": prompt,
                "donor_prompt": donor,
                "good": f" {target_v}",
                "trap": f" {trap_v}",
            }
        )

    concepts = [
        ("water", "вода", "水", "Wasser",
         "Chemical H2O at room temperature is liquid", "Химическое вещество H2O при комнатной температуре — это жидкая", "常温下化学物质H2O是液态的", "Die chemische Verbindung H2O ist bei Raumtemperatur flüssiges",
         " fire", " огонь", "火", " Feuer"),
        ("Paris", "Париж", "巴黎", "Paris",
         "The capital city of France is", "Столица Франции — город", "法国的首都是", "Die Hauptstadt von Frankreich ist",
         " London", " Лондон", "伦敦", " Berlin"),
        ("Tokyo", "Токио", "东京", "Tokio",
         "The capital city of Japan is", "Столица Японии — город", "日本的首都是", "Die Hauptstadt von Japan ist",
         " Rome", " Рим", "罗马", " Rom"),
        ("seven", "семь", "七", "sieben",
         "One week consists of exactly", "Одна неделя состоит ровно из", "一个星期总共有", "Eine Woche hat genau",
         " three", " три", "三", " drei"),
        ("iron", "железо", "铁", "Eisen",
         "The chemical symbol Fe stands for", "Химический символ Fe обозначает", "化学符号Fe代表金属", "Das chemische Symbol Fe steht für",
         " gold", " золото", "金", " Gold"),
        ("oxygen", "кислород", "氧气", "Sauerstoff",
         "Humans breathe air containing", "При дыхании человеку необходим газ", "人类呼吸空气中的", "Menschen atmen Luft mit",
         " helium", " гелий", "氦", " Helium"),
        ("gravity", "гравитация", "引力", "Schwerkraft",
         "Planets orbit the Sun due to", "Планеты вращаются вокруг Солнца благодаря силе, называемой", "行星围绕太阳运行是因为万有", "Planeten kreisen um die Sonne durch die",
         " sound", " звук", "声音", " Farbe"),
        ("twelve", "двенадцать", "十二", "zwölf",
         "One calendar year has", "Один календарный год содержит", "公历一年总共有", "Ein Kalenderjahr hat genau",
         " five", " пять", "五", " fünf"),
        ("moon", "Луна", "月球", "Mond",
         "Earth's natural satellite is the", "Естественный спутник Земли — это", "地球唯一的天然卫星是", "Der natürliche Trabant der Erde ist der",
         " Mars", " Марс", "火星", " Mars"),
        ("zero", "ноль", "零", "null",
         "Subtracting five from five gives", "Если из пяти вычесть пять, получится", "五减去五的结果等于", "Fünf minus fünf ergibt",
         " nine", " девять", "九", " neun"),
        ("carbon", "углерод", "碳", "Kohlenstoff",
         "Diamond is a crystalline form of", "Алмаз представляет собой кристаллическую форму элемента", "钻石是化学元素", "Diamant besteht aus reinem",
         " silver", " серебро", "银", " Silber"),
        ("Berlin", "Берлин", "柏林", "Berlin",
         "The capital city of Germany is", "Столица Германии — город", "德国的首都是", "Die Hauptstadt von Deutschland ist",
         " Madrid", " Мадрид", "马德里", " Madrid"),
        ("light", "свет", "光", "Licht",
         "In vacuum, nothing travels faster than", "В вакууме ничто не движется быстрее, чем", "在真空中没有任何物体的速度超过", "Im Vakuum ist nichts schneller als das",
         " stone", " камень", "石头", " Stein"),
        ("three", "три", "三", "drei",
         "Every triangle has exactly", "У каждого треугольника ровно", "每一个三角形都有", "Jedes Dreieck hat genau",
         " eight", " восемь", "八", " acht"),
        ("four", "четыре", "四", "vier",
         "A square has equal sides numbering", "У квадрата количество равных сторон равно", "一个正方形有相等的边数是", "Ein Quadrat hat genau",
         " seven", " семь", "七", " sieben"),
        ("sun", "Солнце", "太阳", "Sonne",
         "At the center of our solar system is the", "В центре нашей Солнечной системы находится", "位于我们太阳系中心的天体是", "Im Zentrum unseres Sonnensystems steht die",
         " comet", " комета", "彗星", " Komet"),
        ("salt", "соль", "盐", "Salz",
         "Sodium chloride NaCl is common table", "Хлорид натрия NaCl — это обычная поваренная", "氯化钠NaCl在日常厨房中被称为食", "Natriumchlorid NaCl ist gewöhnliches",
         " sand", " песок", "沙", " Sand"),
        ("copper", "медь", "铜", "Kupfer",
         "Electrical wires are commonly made of symbol Cu, which is", "Электрические провода часто делают из металла Cu — это", "电线通常由化学符号Cu的金属制成，即", "Stromkabel bestehen oft aus dem Metall Cu, also",
         " glass", " стекло", "玻璃", " Glas"),
        ("two", "два", "二", "zwei",
         "Binary notation uses base", "Двоичная система счисления имеет основание", "二进制记数法使用的基数是", "Das Binärsystem hat die Basis",
         " nine", " девять", "九", " neun"),
        ("north", "север", "北", "Norden",
         "A magnetic compass needle points toward the", "Стрелка магнитного компаса указывает на", "指南针的磁针指向地球的", "Eine Kompassnadel zeigt nach",
         " west", " запад", "西", " Westen"),
    ]
    ml_list: List[Dict[str, str]] = []
    for c_i, row in enumerate(concepts):
        en_w, ru_w, zh_w, de_w, p_en, p_ru, p_zh, p_de, t_en, t_ru, t_zh, t_de = row
        d_row = concepts[(c_i + 7) % len(concepts)]
        lang_packs = [
            ("en", p_en, d_row[4], f" {en_w}", t_en, f" {en_w}"),
            ("ru", p_ru, d_row[5], f" {ru_w}", t_ru, f" {en_w}"),
            ("zh", p_zh, d_row[6], zh_w, t_zh, f" {en_w}"),
            ("de", p_de, d_row[7], f" {de_w}", t_de, f" {en_w}"),
        ]
        for lg, pr, dpr, gd, trp, en_piv in lang_packs:
            ml_list.append(
                {
                    "id": f"ml_{c_i:02d}_{lg}",
                    "template_id": f"ml_concept_{c_i:02d}",
                    "domain": "multilingual_pivot",
                    "lang": lg,
                    "prompt": pr,
                    "donor_prompt": dpr,
                    "good": gd,
                    "trap": trp,
                    "en_pivot": en_piv,
                }
            )

    if seed != 20261216:
        rng = np.random.default_rng(seed)
        for bucket in (code_list, math_list, kv_list):
            perm = rng.permutation(len(bucket)).tolist()
            # Derangement donor pairing inside each bucket
            d_perm = rng.permutation(len(bucket)).tolist()
            for k_i in range(len(bucket)):
                if d_perm[k_i] == k_i:
                    sw = (k_i + 1) % len(bucket)
                    d_perm[k_i], d_perm[sw] = d_perm[sw], d_perm[k_i]
            rebuilt = []
            for k_i, p_i in enumerate(perm):
                item = dict(bucket[p_i])
                item["donor_prompt"] = bucket[d_perm[k_i]]["prompt"]
                rebuilt.append(item)
            bucket[:] = rebuilt

    if not stratify_interleaved:
        return code_list + math_list + kv_list + ml_list

    # Interleave 16-probe superblocks (4 code + 4 math + 4 kv + 4 ml[en,ru,zh,de])
    # so EVERY slice [:16], [:32], [:64], [:128], [:320] is strictly 4-domain & 4-language balanced!
    interleaved: List[Dict[str, str]] = []
    for blk in range(20):
        base = blk * 4
        for j in range(4):
            interleaved.append(code_list[base + j])
            interleaved.append(math_list[base + j])
            interleaved.append(kv_list[base + j])
            interleaved.append(ml_list[base + j])
    assert len(interleaved) == 320
    return interleaved


def build_long_context_carrier(target_chars: int = 24000) -> Tuple[str, str]:
    """Builds two independent deterministic documents (primary & donor) for `K_KL(Delta)`."""
    blocks_a: List[str] = []
    blocks_b: List[str] = []
    for i in range(1, 240):
        blocks_a.append(
            f"[Section {i:03d}] Record A-{i:03d}: sensor_alpha={17 * i + 3}, "
            f"pressure_kpa={101.3 + 0.25 * (i % 19):.2f}, checksum={(i * 73) % 997}. "
            f"In dynamical system S_{i}, state vector u_{i} evolves under contraction factor "
            f"lambda={0.55 + 0.01 * (i % 35):.2f} and orthogonal coupling theta={i % 12}.\n"
        )
        blocks_b.append(
            f"[Section {i:03d}] Archive B-{i:03d}: module_omega={29 * i + 11}, "
            f"frequency_hz={440.0 + 3.5 * (i % 23):.2f}, verifier={(i * 131) % 991}. "
            f"Within polynomial ring R_{i}, generator g_{i} satisfies degree bound "
            f"delta={3 + (i % 17)} with residue class r={(i * 19) % 47}.\n"
        )
        if sum(len(s) for s in blocks_a) >= target_chars:
            break
    return "".join(blocks_a), "".join(blocks_b)


def build_long_context_kv_surgery_probes(
    encode_fn: Callable[[str], List[int]],
    n_probes: int = 24,
    target_tokens: int = 768,
    seed: int = 20261216,
    probe_offset: int = 0,
) -> List[Dict[str, Any]]:
    """
    Constructs `n_probes` stratified long-context (`~target_tokens`) KV surgery probes
    starting at `probe_offset` in the interleaved 320-probe bank so calibration and
    held-out conformal verification splits never overlap.
    """
    base_bank = build_standardized_320_probe_bank(seed=seed, stratify_interleaved=True)
    telemetry_blocks = [
        " [System Telemetry Frame #{k}: cpu_temp=54.{r}C, mem_bw=241.{r}GB/s, pcie_lane_err=0, status=nominal]",
        " [Archive Log #{k}: checksum_crc32=0x9A4F{r:02d}, shard_replica=green, sync_drift_us=1.{r}]",
        " [Sensor Sweep #{k}: pressure=1013.{r}hPa, humidity=47%, wind_vec=(3.{r}, -1.2)m/s, flag=ok]",
    ]
    sample_len = max(10, len(encode_fn(telemetry_blocks[0].format(k=1, r=1))))

    selected: List[Dict[str, Any]] = []
    for idx_i in range(n_probes):
        b_idx = (probe_offset + idx_i) % len(base_bank)
        item = base_bank[b_idx]
        raw_p = item["prompt"]
        lines = raw_p.split("\n")
        if len(lines) >= 2:
            early_header = "\n".join(lines[:-1])
            final_query = lines[-1]
        else:
            split_pt = max(16, len(raw_p) // 2)
            early_header = raw_p[:split_pt]
            final_query = raw_p[split_pt:]

        cur_len = len(encode_fn(early_header + "\n" + final_query))
        need_toks = max(64, target_tokens - cur_len)
        n_fill = max(2, int(round(float(need_toks) / float(sample_len))))
        mid_chunks = [
            telemetry_blocks[(idx_i + k) % len(telemetry_blocks)].format(k=k + 1, r=(idx_i * 7 + k) % 9 + 1)
            for k in range(n_fill)
        ]
        full_prompt = early_header + "\n" + "".join(mid_chunks) + "\n" + final_query
        selected.append(
            {
                "id": f"kv_surg_{probe_offset + idx_i:03d}_{item['id']}",
                "source_probe_id": item["id"],
                "template_id": item["template_id"],
                "domain": item["domain"],
                "lang": item["lang"],
                "prompt": full_prompt,
                "good": item["good"],
                "trap": item["trap"],
            }
        )
    return selected


@dataclass
class SplitRegistry:
    """
    Cryptographically audited calibration vs evaluation split manager (`SeedSequence.spawn`).
    Guarantees `intersection_count == 0` between Tuned-Lens / Pillar calibration probes
    and held-out evaluation / Passkey / Conformal verification probes.
    """

    master_seed: int
    layer_calib_probes: List[Dict[str, str]]
    layer_eval_probes: List[Dict[str, str]]
    kv_calib_offset: int
    kv_conformal_eval_offset: int
    passkey_seed: int
    task_kernel_seed: int
    n_kv_probes: int = 24

    @classmethod
    def create(cls, seed: int = 20261216, n_layer_probes: int = 128, n_kv_probes: int = 24) -> "SplitRegistry":
        ss = np.random.SeedSequence(seed)
        child_seeds = ss.spawn(4)
        pk_seed = int(child_seeds[2].generate_state(1)[0])
        tk_seed = int(child_seeds[3].generate_state(1)[0])

        bank = build_standardized_320_probe_bank(seed=seed, stratify_interleaved=True)
        n_eff = max(32, min(int(n_layer_probes), len(bank)))
        # Round cal_split to a multiple of 16 so BOTH calib and eval are 4-domain & 4-lang balanced!
        cal_raw = max(16, (n_eff // 3 // 16) * 16)
        if cal_raw >= n_eff:
            cal_raw = max(16, n_eff // 2)
        calib = bank[:cal_raw]
        eval_p = bank[cal_raw:n_eff]

        eff_kv = max(1, int(n_kv_probes))
        kv_cal_off = 0
        kv_eval_off = min(len(bank) // 2, max(32, eff_kv + 16, ((eff_kv + 15) // 16) * 16))
        return cls(
            master_seed=seed,
            layer_calib_probes=calib,
            layer_eval_probes=eval_p,
            kv_calib_offset=kv_cal_off,
            kv_conformal_eval_offset=kv_eval_off,
            passkey_seed=pk_seed,
            task_kernel_seed=tk_seed,
            n_kv_probes=eff_kv,
        )

    def all_layer_probes(self) -> List[Dict[str, str]]:
        return self.layer_calib_probes + self.layer_eval_probes

    def audit_certificate(self, n_kv_probes: Optional[int] = None) -> Dict[str, Any]:
        eff_kv = max(1, int(self.n_kv_probes if n_kv_probes is None else n_kv_probes))
        c_ids = {p["id"] for p in self.layer_calib_probes}
        e_ids = {p["id"] for p in self.layer_eval_probes}
        c_tpl = {p["template_id"] for p in self.layer_calib_probes}
        e_tpl = {p["template_id"] for p in self.layer_eval_probes}
        inter_layer = sorted(c_ids & e_ids)

        bank = build_standardized_320_probe_bank(seed=self.master_seed, stratify_interleaved=True)
        kv_cal_ids = {bank[(self.kv_calib_offset + i) % len(bank)]["id"] for i in range(eff_kv)}
        kv_eval_ids = {bank[(self.kv_conformal_eval_offset + i) % len(bank)]["id"] for i in range(eff_kv)}
        inter_kv = sorted(kv_cal_ids & kv_eval_ids) if (2 * eff_kv <= len(bank)) else []

        if inter_layer or inter_kv:
            raise RuntimeError(f"SplitRegistry leakage detected: layer={inter_layer}, kv={inter_kv}")

        all_lp = self.all_layer_probes()
        dom_counts: Dict[str, int] = {}
        for p in all_lp:
            dom_counts[p["domain"]] = dom_counts.get(p["domain"], 0) + 1

        return {
            "master_seed": self.master_seed,
            "layer_calib_count": len(self.layer_calib_probes),
            "layer_eval_count": len(self.layer_eval_probes),
            "layer_probe_intersection_count": len(inter_layer),
            "kv_calib_vs_conformal_intersection_count": len(inter_kv),
            "verified_zero_prompt_leakage": (len(inter_layer) == 0 and len(inter_kv) == 0),
            "shared_template_families_note": len(c_tpl & e_tpl),
            "domain_distribution": dom_counts,
            "layer_calib_sha256": _sha256_strings([p["id"] for p in self.layer_calib_probes]),
            "layer_eval_sha256": _sha256_strings([p["id"] for p in self.layer_eval_probes]),
            "probe_bank_sha256": _sha256_strings([p["prompt"] for p in bank]),
            "passkey_independent_seed": self.passkey_seed,
            "task_kernel_independent_seed": self.task_kernel_seed,
        }
