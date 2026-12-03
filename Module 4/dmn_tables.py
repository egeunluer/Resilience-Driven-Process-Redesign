#!/usr/bin/env python3
"""
Module 4: decision trees -> readable DMN 1.3 decision tables and a BPMN 2.0 fragment,
and the DMN policy the benchmark plays (Module 4/module4_implementation_plan.md, §5).

- Units: the inverse of loan_env._obs per log. Every numeric feature is a linear
  function of a readable quantity (hours, days, %, counts), clipped; a tree split on the
  scaled feature is the same split on the readable quantity. One-hot groups (stage_*,
  cause_*) become one string input each, booleans one boolean input.
- tree_rules(): a fitted tree (distill_viper.TableTree) -> rules, one per leaf, each a
  box: numeric (lo, hi] in readable units, a set of categories, or a boolean.
- write_dmn() / read_dmn(): DMN 1.3 XML, hit policy UNIQUE, one decision table per
  failure type; read_dmn() parses the delivered file back (our FEEL subset: -, < <= > >=,
  (a..b], "x", "x","y", not("x"), true, false).
- DmnPolicy: plays the parsed tables on the simulator's observations, so the benchmark
  tests the delivered artifact, not the sklearn trees.
- write_bpmn(): per shock cause a blocked step with a boundary error event -> a
  business-rule task calling the cause's table -> exclusive gateway -> recovery tasks
  -> back to the step; a conditional boundary event (slack <= 48 h) on the waiting task
  calls the SLA-alert table. With DI, so it renders in Camunda Modeler / bpmn.io.

  python3 dmn_tables.py --selftest      # offline: synthetic trees, no simulation
"""
import argparse
import math
import re
import xml.etree.ElementTree as ET
from xml.dom import minidom

import numpy as np

import rims_path  # noqa: F401  (Modules 2-3 on the path, working directory)
from loan_model.simulator import escalation_team

DMN_NS = 'https://www.omg.org/spec/DMN/20191111/MODEL/'
DMNDI_NS = 'https://www.omg.org/spec/DMN/20191111/DMNDI/'
DC_NS = 'http://www.omg.org/spec/DMN/20180521/DC/'
BPMN_NS = 'http://www.omg.org/spec/BPMN/20100524/MODEL'
BPMNDI_NS = 'http://www.omg.org/spec/BPMN/20100524/DI'
BDC_NS = 'http://www.omg.org/spec/DD/20100524/DC'
DI_NS = 'http://www.omg.org/spec/DD/20100524/DI'
CAMUNDA_NS = 'http://camunda.org/schema/1.0/bpmn'
XSI_NS = 'http://www.w3.org/2001/XMLSchema-instance'
ALERT = 'sla_risk'
INF = math.inf


def fmt(v):
    """A threshold as written in the table: 6 significant digits."""
    return format(float(v), '.6g')


def ftype_of(env, d):
    """Table key of a decision: the SLA alert, or the failure that blocked the case."""
    return ALERT if d.failure_type == env.alert_type else d.cause


# ------------------------------------------------------------------------ units
class Units:
    """Readable inputs of the observation of one log (inverse of loan_env._obs).

    numeric[f] = (input name, label, a, b, scaled lo, scaled hi): readable = a * x + b."""
    SIGNED = {'q', 'rolling_q', 'slack', 'expiry_left'}       # clipped to [-1, 1], the rest [0, 1]
    BOOL = {'disruption_active': ('shock_active', 'Shock still active'),
            'working_hours': ('working_hours', 'Within working hours'),
            'alert': ('sla_alert', 'Decision is an SLA-risk alert'),
            'fraud': ('fraud_flag', 'Case has a fraud flag'),
            'spike_cohort': ('demand_spike_case', 'Case arrived in the demand spike')}

    def __init__(self, obs_names, stages, causes, scenarios, q_center, open_scale, daily_arrivals, max_retries,
                 deadlines_s, team_size, allowed, actions):
        self.obs_names = list(obs_names)
        self.stages, self.causes, self.scenarios = list(stages), list(causes), list(scenarios)
        self.deadlines_s = dict(deadlines_s)
        self.team_size = dict(team_size)              # cause -> backup workers
        self.allowed = {k: list(v) for k, v in allowed.items()}
        self.actions = list(actions)
        sizes = {self.team_size[c] for c in self.causes if c in self.team_size}
        esc = (('free_backup_workers', 'Free backup workers', float(sizes.pop()))
               if len(sizes) == 1 else ('free_backup_workers_pct', 'Free backup workers (% of team)', 100.0))
        lin = {
            'since_onset': ('hours_since_onset', 'Hours since the shock began (168 = a week or more)', 168.0, 0.0),
            'since_end': ('hours_since_restore', 'Hours since the service was restored (168 = a week or more)',
                          168.0, 0.0),
            'hour_of_day': ('hour_of_day', 'Hour of the day', 24.0, 0.0),
            'esc_free': (esc[0], esc[1], esc[2], 0.0),
            'pending': ('decisions_waiting', 'Recovery decisions waiting (100 = 100 or more)', 100.0, 0.0),
            'blocked': ('cases_hit', 'Cases hit by the shock so far (500 = 500 or more)', 500.0, 0.0),
            'blocked_slack_lt2d': ('hit_cases_slack_lt_2d_pct', 'Hit cases with less than 2 days of slack (%)',
                                   100.0, 0.0),
            'blocked_slack_2_7d': ('hit_cases_slack_2_7d_pct', 'Hit cases with 2-7 days of slack (%)', 100.0, 0.0),
            'q': ('on_track_pct', 'Open cases on track, Q (%)', 15.0, 100.0 * q_center),
            'rolling_q': ('on_track_pct_rolling', 'Open cases on track, rolling mean (%)', 15.0, 100.0 * q_center),
            'open_cases': ('open_cases', f'Open cases ({open_scale:g} = {open_scale:g} or more)',
                           float(open_scale), 0.0),
            'arrivals_24h': ('arrivals_24h', 'New cases in the last 24 h', 3.0 * daily_arrivals, 0.0),
            'queued': ('work_items_queued', 'Work items waiting for a worker (200 = 200 or more)', 200.0, 0.0),
            'slack': ('slack_pct_of_deadline', 'Slack: time left to the stage deadline (% of the deadline; '
                      '100 = no deadline)', 100.0, 0.0),
            'age': ('case_age_days', 'Case age (days; 60 = 60 or more)', 60.0, 0.0),
            'expiry_left': ('days_to_external_deadline', 'Days to the offer expiry / payment due date '
                            '(31 = 31 or more, or none)', 31.0, 0.0),
            'attempts': ('attempts', 'Decisions on this case so far', 5.0, 0.0),
            'retries_left': ('retries_left', 'Retries left for this case', float(max_retries), 0.0),
            'visit': ('stage_visit', 'Visit of the current stage (1st, 2nd, ...)', 3.0, 0.0),
            'offers': ('offers', 'Offers made so far', 3.0, 0.0),
        }
        self.numeric = {f: (n, lab, a, b, -1.0 if f in self.SIGNED else 0.0, 1.0) for f, (n, lab, a, b) in lin.items()}

    @classmethod
    def from_env(cls, env):
        rc = env.cfg['recovery']
        spec = rc['escalate']
        team = escalation_team(env.sm.m, env.sm.pool, list(spec['work_items'].values()), spec['team_per_item'])
        size = {c: len(team.get(item, [])) for c, item in spec['work_items'].items()}
        allowed = {k: v for k, v in rc['allowed'].items() if not k.startswith('_')}
        return cls(env.obs_names, env.stages, env.causes, env.scenarios, env.q_center, env.open_scale,
                   env.normal_daily_arrivals, env.max_retries, env.deadline, size, allowed, env.actions)

    def group(self, f):
        """('stage', value) / ('cause', value) for a one-hot feature, else None."""
        for g in ('stage', 'cause'):
            if f.startswith(g + '_') and f[len(g) + 1:] in (self.stages if g == 'stage' else self.causes):
                return g, f[len(g) + 1:]
        return None

    def categories(self, g):
        return self.stages if g == 'stage' else self.causes

    def input_of(self, f):
        """(name, label, type) of the table input a feature belongs to."""
        grp = self.group(f)
        if grp:
            return grp[0], {'stage': 'Stage of the case', 'cause': 'Failure that blocked the case'}[grp[0]], 'string'
        if f in self.BOOL:
            return self.BOOL[f] + ('boolean',)
        if f in self.numeric:
            return self.numeric[f][0], self.numeric[f][1], 'number'
        raise KeyError(f'feature {f!r} has no readable input')

    def readable(self, f, x):
        n, _, a, b, _, _ = self.numeric[f]
        return a * x + b

    def scaled(self, f, v):
        n, _, a, b, _, _ = self.numeric[f]
        return (v - b) / a

    def inputs_from_obs(self, obs):
        """All readable inputs of one observation (dict input name -> value)."""
        o = dict(zip(self.obs_names, np.asarray(obs, dtype=float)))
        out = {}
        for f, (n, _, a, b, _, _) in self.numeric.items():
            if f in o:
                out[n] = a * o[f] + b
        for f, (n, _) in self.BOOL.items():
            if f in o:
                out[n] = bool(o[f] > 0.5)
        for g in ('stage', 'cause'):
            hot = [c for c in self.categories(g) if o.get(f'{g}_{c}', 0.0) > 0.5]
            out[g] = hot[0] if hot else None
        return out

    def domain(self, name):
        """Readable range of a numeric input: (lo, hi)."""
        for f, (n, _, a, b, lo, hi) in self.numeric.items():
            if n == name:
                return a * lo + b, a * hi + b
        raise KeyError(name)


# ----------------------------------------------------------------- tree -> rules
def tree_rules(tt, units, stats=None):
    """Rules of one TableTree: list of dicts {conds: {input: cond}, action, leaf}.

    cond: ('num', lo, hi) readable, (lo, hi]; ('cat', frozenset); ('bool', value)."""
    if tt.clf is None:
        return [{'conds': {}, 'action': units.actions[tt.const], 'leaf': 0}]
    t = tt.clf.tree_
    classes = tt.clf.classes_
    rules = []
    leaf_action = lambda node: units.actions[int(classes[int(np.argmax(t.value[node][0]))])]

    def acts(node):
        if t.children_left[node] == -1:
            return {leaf_action(node)}
        return acts(t.children_left[node]) | acts(t.children_right[node])

    def leaves(node):
        if t.children_left[node] == -1:
            return [int(node)]
        return leaves(t.children_left[node]) + leaves(t.children_right[node])

    def walk(node, conds):
        # a subtree whose leaves all give the same action is one rule (CART splits that
        # only purify the class shares are dropped; the decisions are unchanged)
        a = acts(node)
        if len(a) == 1:
            rules.append({'conds': dict(conds), 'action': a.pop(), 'leaf': leaves(node)})
            return
        f = tt.feats[t.feature[node]]
        thr = float(t.threshold[node])
        name, _, typ = units.input_of(f)
        for side, child in (('le', t.children_left[node]), ('gt', t.children_right[node])):
            c = dict(conds)
            grp = units.group(f)
            if grp:                                   # one-hot: <= 0.5 is "not this category"
                cur = c.get(name, ('cat', frozenset(units.categories(grp[0]))))[1]
                c[name] = ('cat', cur - {grp[1]} if side == 'le' else cur & {grp[1]})
            elif typ == 'boolean':
                c[name] = ('bool', side == 'gt')
            else:
                v = float(fmt(units.readable(f, thr)))
                lo, hi = c.get(name, ('num', -INF, INF))[1:]
                c[name] = ('num', lo, min(hi, v)) if side == 'le' else ('num', max(lo, v), hi)
            walk(child, c)
    walk(0, {})
    return rules


def table_inputs(rules, units, tt):
    """Inputs of a table, in feature order (only those the rules test)."""
    used = {n for r in rules for n in r['conds']}
    seen, out = set(), []
    for f in tt.feats:
        n, lab, typ = units.input_of(f)
        if n in used and n not in seen:
            seen.add(n)
            out.append((n, lab, typ))
    return out


# --------------------------------------------------------------------- FEEL text
def cond_text(c, units, name):
    if c is None:
        return '-'
    if c[0] == 'num':
        lo, hi = c[1], c[2]
        if lo == -INF and hi == INF:
            return '-'
        if lo == -INF:
            return f'<= {fmt(hi)}'
        if hi == INF:
            return f'> {fmt(lo)}'
        return f'({fmt(lo)}..{fmt(hi)}]'
    if c[0] == 'bool':
        return 'true' if c[1] else 'false'
    cats = units.categories(name)
    keep = [x for x in cats if x in c[1]]
    if len(keep) == len(cats):
        return '-'
    drop = [x for x in cats if x not in c[1]]
    q = lambda xs: ','.join(f'"{x}"' for x in xs)
    return q(keep) if len(keep) <= len(drop) else f'not({q(drop)})'


def parse_cond(text, typ):
    text = text.strip()
    if text in ('-', ''):
        return None
    if typ == 'boolean':
        return ('bool', text == 'true')
    if typ == 'string':
        neg = text.startswith('not(')
        vals = frozenset(re.findall(r'"([^"]*)"', text))
        return ('notcat', vals) if neg else ('cat', vals)
    m = re.fullmatch(r'\((\S+)\.\.(\S+)\]', text)
    if m:
        return ('num', float(m.group(1)), float(m.group(2)))
    m = re.fullmatch(r'(<=|>)\s*(\S+)', text)
    if m:
        v = float(m.group(2))
        return ('num', -INF, v) if m.group(1) == '<=' else ('num', v, INF)
    raise ValueError(f'unsupported FEEL unary test {text!r}')


def matches(c, v):
    if c is None:
        return True
    if c[0] == 'num':
        return c[1] < v <= c[2]
    if c[0] == 'bool':
        return bool(v) == c[1]
    if c[0] == 'cat':
        return v in c[1]
    return v not in c[1]                                  # notcat


# ----------------------------------------------------------------------- DMN I/O
def write_dmn(path, log, tables, units, deadline_days=None):
    """tables: list of (ftype, rules, inputs, allowed actions, annotations per rule)."""
    ET.register_namespace('', DMN_NS)
    ET.register_namespace('dmndi', DMNDI_NS)
    ET.register_namespace('dc', DC_NS)
    q = lambda tag, ns=DMN_NS: f'{{{ns}}}{tag}'
    defs = ET.Element(q('definitions'), {'id': f'{log}_recovery', 'name': f'Recovery decisions ({log})',
                                         'namespace': f'http://thesis/resilience/{log}'})
    dmndi = ET.Element(q('DMNDI', DMNDI_NS))
    diagram = ET.SubElement(dmndi, q('DMNDiagram', DMNDI_NS), {'id': 'drd'})
    for k, (ftype, rules, inputs, allowed, notes) in enumerate(tables):
        did = f'decide_{ftype}'
        dec = ET.SubElement(defs, q('decision'), {'id': did, 'name': f'Recovery action: {ftype}'})
        dt = ET.SubElement(dec, q('decisionTable'), {'id': f'{did}_table', 'hitPolicy': 'UNIQUE'})
        for i, (name, lab, typ) in enumerate(inputs):
            inp = ET.SubElement(dt, q('input'), {'id': f'{did}_in{i}', 'label': lab})
            ex = ET.SubElement(inp, q('inputExpression'), {'id': f'{did}_ex{i}', 'typeRef': typ})
            ET.SubElement(ex, q('text')).text = name
        out = ET.SubElement(dt, q('output'), {'id': f'{did}_out', 'name': 'action', 'label': 'Recovery action',
                                              'typeRef': 'string'})
        ov = ET.SubElement(out, q('outputValues'))
        ET.SubElement(ov, q('text')).text = ','.join(f'"{a}"' for a in allowed)
        for j, r in enumerate(rules):
            rule = ET.SubElement(dt, q('rule'), {'id': f'{did}_r{j}'})
            ET.SubElement(rule, q('description')).text = notes[j] if notes else ''
            for i, (name, _, _) in enumerate(inputs):
                ie = ET.SubElement(rule, q('inputEntry'), {'id': f'{did}_r{j}_i{i}'})
                ET.SubElement(ie, q('text')).text = cond_text(r['conds'].get(name), units, name)
            oe = ET.SubElement(rule, q('outputEntry'), {'id': f'{did}_r{j}_o'})
            ET.SubElement(oe, q('text')).text = f'"{r["action"]}"'
        sh = ET.SubElement(diagram, q('DMNShape', DMNDI_NS), {'id': f'{did}_di', 'dmnElementRef': did})
        ET.SubElement(sh, q('Bounds', DC_NS), {'x': str(160 + 220 * k), 'y': '100', 'width': '180', 'height': '80'})
    defs.append(dmndi)
    _write(defs, path)


def _write(root, path):
    txt = minidom.parseString(ET.tostring(root, encoding='unicode')).toprettyxml(indent='  ')
    open(path, 'w').write(txt)


def read_dmn(path):
    """{ftype: {'inputs': [(name, type)], 'rules': [(conds list, action)], 'allowed': [...]}}."""
    ns = {'d': DMN_NS}
    root = ET.parse(path).getroot()
    out = {}
    for dec in root.findall('d:decision', ns):
        ftype = dec.get('id')[len('decide_'):]
        dt = dec.find('d:decisionTable', ns)
        inputs = [(i.find('d:inputExpression/d:text', ns).text, i.find('d:inputExpression', ns).get('typeRef'))
                  for i in dt.findall('d:input', ns)]
        allowed = re.findall(r'"([^"]*)"', dt.find('d:output/d:outputValues/d:text', ns).text)
        rules = []
        for r in dt.findall('d:rule', ns):
            ents = [e.find('d:text', ns).text or '-' for e in r.findall('d:inputEntry', ns)]
            conds = [parse_cond(t, typ) for t, (_, typ) in zip(ents, inputs)]
            act = re.findall(r'"([^"]*)"', r.find('d:outputEntry/d:text', ns).text)[0]
            rules.append((conds, act))
        out[ftype] = {'inputs': inputs, 'rules': rules, 'allowed': allowed}
    return out


def evaluate(table, values):
    """The action of the unique rule matching the readable inputs (UNIQUE hit policy)."""
    hits = [a for conds, a in table['rules']
            if all(matches(c, values.get(n)) for c, (n, _) in zip(conds, table['inputs']))]
    if len(hits) != 1:
        raise ValueError(f'{len(hits)} rules match {values} (hit policy UNIQUE)')
    return hits[0]


class DmnPolicy:
    """Recovery action from the delivered DMN file: ftype + observation -> action."""

    def __init__(self, path, units):
        self.tables, self.units = read_dmn(path), units

    def action(self, ftype, obs):
        return evaluate(self.tables[ftype], self.units.inputs_from_obs(obs))


# --------------------------------------------------------------------------- BPMN
ACTION_LABEL = {'retry': 'Retry automatically', 'reassign': 'Reassign to the front of the queue',
                'substitute': 'Use the alternative channel', 'escalate': 'Escalate to a backup worker'}


def blocked_label(spec):
    b = spec.get('blocks', {})
    if b.get('work_items'):
        return ' / '.join(b['work_items'])
    if b.get('transitions'):
        src = sorted({s for s, _ in b['transitions']})
        dst = sorted({t for _, t in b['transitions']})
        return f"Hand-over {'/'.join(src)} -> {'/'.join(dst)}"
    if spec.get('mechanism') == 'routing_surge':
        return f"Stage {spec['stage']} (cases routed to {spec['exit']})"
    return spec.get('failure_type', 'step')


def write_bpmn(path, log, cfg, dmn_file):
    """Recovery fragment: one row per shock cause of the training cycle."""
    ET.register_namespace('bpmn', BPMN_NS)
    ET.register_namespace('bpmndi', BPMNDI_NS)
    ET.register_namespace('dc', BDC_NS)
    ET.register_namespace('di', DI_NS)
    ET.register_namespace('camunda', CAMUNDA_NS)
    ET.register_namespace('xsi', XSI_NS)
    b = lambda tag: f'{{{BPMN_NS}}}{tag}'
    defs = ET.Element(b('definitions'), {'id': f'{log}_recovery_defs', 'targetNamespace': f'http://thesis/resilience/{log}'})
    errors = {}
    proc = ET.Element(b('process'), {'id': f'{log}_recovery', 'name': f'Recovery from shocks ({log})',
                                     'isExecutable': 'true'})
    ET.SubElement(proc, b('documentation')).text = f'Recovery decisions: {dmn_file}'
    plane_items = []                    # (element id, kind, (x, y, w, h)) or ('edge', id, waypoints)
    alert_thr = cfg.get('sla_alert', {}).get('slack_threshold_h', 48)
    allowed = cfg['recovery']['allowed']
    cells = [c[0] for c in cfg['training_cycle']['cells']]
    row_y = 80

    def node(tag, nid, name, box, **attrs):
        e = ET.SubElement(proc, b(tag), {'id': nid, **({'name': name} if name else {}), **attrs})
        plane_items.append(('shape', nid, box, tag))
        return e

    def flow(fid, src, dst, pts, cond=None):
        f = ET.SubElement(proc, b('sequenceFlow'), {'id': fid, 'sourceRef': src, 'targetRef': dst})
        if cond:
            ce = ET.SubElement(f, b('conditionExpression'), {f'{{{XSI_NS}}}type': 'bpmn:tFormalExpression'})
            ce.text = cond
        plane_items.append(('edge', fid, pts, None))

    for k, scen in enumerate(cells):
        spec = cfg['scenarios'][scen]
        cause = spec['failure_type']
        acts = [a for a in allowed[cause] if a != 'do_nothing'] + ['do_nothing']     # waiting last
        surge = spec['mechanism'] == 'routing_surge'
        p = f'r{k}'
        y = row_y
        start, task, end = f'{p}_start', f'{p}_step', f'{p}_end'
        node('startEvent', start, 'Case reaches the step', (150, y + 22, 36, 36))
        node('task', task, blocked_label(spec), (240, y, 160, 80))
        node('endEvent', end, 'Step done', (470, y + 22, 36, 36))
        flow(f'{p}_f1', start, task, [(186, y + 40), (240, y + 40)])
        flow(f'{p}_f2', task, end, [(400, y + 40), (470, y + 40)])
        err = f'err_{cause}'
        if err not in errors:
            errors[err] = ET.Element(b('error'), {'id': err, 'name': cause, 'errorCode': cause})
        ev = f'{p}_blocked'
        e = ET.SubElement(proc, b('boundaryEvent'), {'id': ev, 'name': f'Blocked: {cause}', 'attachedToRef': task})
        ET.SubElement(e, b('errorEventDefinition'), {'id': f'{ev}_def', 'errorRef': err})
        plane_items.append(('shape', ev, (302, y + 62, 36, 36), 'boundaryEvent'))
        brt, gw, merge = f'{p}_decide', f'{p}_gw', f'{p}_merge'
        by = y + 150
        node('businessRuleTask', brt, f'Decide recovery ({cause})', (240, by, 160, 80),
             **{f'{{{CAMUNDA_NS}}}decisionRef': f'decide_{cause}', f'{{{CAMUNDA_NS}}}resultVariable': 'action',
                f'{{{CAMUNDA_NS}}}mapDecisionResult': 'singleEntry'})
        flow(f'{p}_f3', ev, brt, [(320, y + 98), (320, by)])
        node('exclusiveGateway', gw, 'Action?', (465, by + 15, 50, 50))
        flow(f'{p}_f4', brt, gw, [(400, by + 40), (465, by + 40)])
        merge_y = by + 15
        ys = [by + 100 * i for i in range(len(acts))]
        node('exclusiveGateway', merge, None, (800, merge_y, 50, 50))
        for i, a in enumerate(acts):
            tid = f'{p}_{a}'
            lab = ('Normal loop (wait for the documents)' if surge else 'Wait for the restore') \
                if a == 'do_nothing' else ACTION_LABEL[a]
            node('task', tid, lab, (580, ys[i], 160, 80))
            into = [(490, by + 65), (490, ys[i] + 40), (580, ys[i] + 40)] if i else [(515, by + 40), (580, by + 40)]
            flow(f'{p}_g{i}', gw, tid, into, cond=f'action = "{a}"')
            out = [(740, ys[i] + 40), (825, ys[i] + 40), (825, merge_y + 50)] if i else [(740, by + 40), (800, by + 40)]
            flow(f'{p}_m{i}', tid, merge, out)
        flow(f'{p}_back', merge, task, [(850, merge_y + 25), (880, merge_y + 25), (880, y - 30), (320, y - 30),
                                         (320, y)])
        # SLA alert on the waiting task
        wt = f'{p}_do_nothing'
        wy = ys[-1]
        al = f'{p}_alert'
        e = ET.SubElement(proc, b('boundaryEvent'), {'id': al, 'name': f'Slack <= {alert_thr} h', 'attachedToRef': wt,
                                                      'cancelActivity': 'true'})
        cd = ET.SubElement(e, b('conditionalEventDefinition'), {'id': f'{al}_def'})
        ce = ET.SubElement(cd, b('condition'), {f'{{{XSI_NS}}}type': 'bpmn:tFormalExpression'})
        ce.text = f'slack_hours <= {alert_thr}'
        plane_items.append(('shape', al, (642, wy + 62, 36, 36), 'boundaryEvent'))
        abrt = f'{p}_decide_alert'
        ay = wy + 140
        node('businessRuleTask', abrt, 'Decide recovery (SLA alert)', (580, ay, 160, 80),
             **{f'{{{CAMUNDA_NS}}}decisionRef': f'decide_{ALERT}', f'{{{CAMUNDA_NS}}}resultVariable': 'action',
                f'{{{CAMUNDA_NS}}}mapDecisionResult': 'singleEntry'})
        flow(f'{p}_f5', al, abrt, [(660, wy + 98), (660, ay)])
        flow(f'{p}_f6', abrt, gw, [(580, ay + 40), (450, ay + 40), (450, by + 40), (465, by + 40)])
        row_y = ay + 160

    for e in errors.values():
        defs.append(e)
    defs.append(proc)
    di = ET.SubElement(defs, f'{{{BPMNDI_NS}}}BPMNDiagram', {'id': f'{log}_diagram'})
    plane = ET.SubElement(di, f'{{{BPMNDI_NS}}}BPMNPlane', {'id': f'{log}_plane', 'bpmnElement': f'{log}_recovery'})
    for kind, eid, geo, tag in plane_items:
        if kind == 'shape':
            attrs = {'id': f'{eid}_di', 'bpmnElement': eid}
            if tag == 'exclusiveGateway':
                attrs['isMarkerVisible'] = 'true'
            s = ET.SubElement(plane, f'{{{BPMNDI_NS}}}BPMNShape', attrs)
            x, y, w, h = geo
            ET.SubElement(s, f'{{{BDC_NS}}}Bounds', {'x': str(x), 'y': str(y), 'width': str(w), 'height': str(h)})
        else:
            s = ET.SubElement(plane, f'{{{BPMNDI_NS}}}BPMNEdge', {'id': f'{eid}_di', 'bpmnElement': eid})
            for x, y in geo:
                ET.SubElement(s, f'{{{DI_NS}}}waypoint', {'x': str(x), 'y': str(y)})
    _write(defs, path)


def check_bpmn(path):
    """Well-formed, every sequence flow / boundary event / gateway reference resolves."""
    root = ET.parse(path).getroot()
    ids = {e.get('id') for e in root.iter() if e.get('id')}
    refs = [(e.get('id'), a, e.get(a)) for e in root.iter() for a in ('sourceRef', 'targetRef', 'attachedToRef',
                                                                       'errorRef', 'bpmnElement') if e.get(a)]
    bad = [r for r in refs if r[2] not in ids]
    if bad:
        raise ValueError(f'unresolved references: {bad[:5]}')
    return len(ids)


# ----------------------------------------------------------------------- selftest
def _selftest():
    """Synthetic trees on random observations: export -> parse -> evaluate == sklearn."""
    import os
    import tempfile
    from sklearn.tree import DecisionTreeClassifier
    from distill_viper import TableTree
    stages, causes = ['complete', 'validation', 'offer'], ['outage_a', 'surge_b']
    names = (['disruption_active', 'since_onset', 'since_end', 'working_hours', 'hour_of_day', 'esc_free',
              'pending', 'blocked', 'blocked_slack_lt2d', 'blocked_slack_2_7d', 'q', 'rolling_q', 'open_cases',
              'arrivals_24h', 'queued', 'scenario_A', 'scenario_B'] + [f'cause_{c}' for c in causes] + ['alert']
             + [f'stage_{s}' for s in stages]
             + ['slack', 'age', 'expiry_left', 'attempts', 'retries_left', 'visit', 'offers', 'fraud', 'spike_cohort'])
    actions = ['do_nothing', 'retry', 'reassign', 'substitute', 'escalate']
    u = Units(names, stages, causes, ['A', 'B'], 0.85, 4000, 86.0, 2, {s: 86400.0 * (i + 3) for i, s in enumerate(stages)},
              {'outage_a': 2, 'surge_b': 2}, {'outage_a': ['do_nothing', 'substitute', 'escalate'],
                                              'surge_b': ['do_nothing', 'retry', 'reassign', 'escalate']}, actions)
    rng = np.random.default_rng(0)
    n = 4000
    X = rng.uniform(0, 1, (n, len(names))).astype(np.float32)
    for f in ('q', 'rolling_q', 'slack', 'expiry_left'):
        X[:, names.index(f)] = rng.uniform(-1, 1, n)
    for grp, vals in (('stage', stages), ('cause', causes)):
        pick = rng.integers(0, len(vals), n)
        for i, v in enumerate(vals):
            X[:, names.index(f'{grp}_{v}')] = (pick == i)
    for f in ('disruption_active', 'working_hours', 'alert', 'fraud', 'spike_cohort'):
        X[:, names.index(f)] = rng.integers(0, 2, n)
    X[:, names.index('esc_free')] = rng.integers(0, 3, n) / 2
    y = np.where(X[:, names.index('slack')] < 0.1, 4, np.where(X[:, names.index('stage_validation')] > 0.5, 2, 0))
    y = np.where((X[:, names.index('esc_free')] == 0) & (y == 4), 3, y)
    y = np.where(rng.uniform(size=n) < 0.1, rng.integers(0, 5, n), y)
    feats = [f for f in names if not f.startswith('scenario_')]
    tables, trees = [], {}
    for K in (2, 8, 32):
        clf = DecisionTreeClassifier(max_leaf_nodes=K, min_samples_leaf=10, random_state=0)
        clf.fit(X[:, [names.index(f) for f in feats]], y)
        tt = TableTree('sla_risk' if K == 32 else f'cause_k{K}', feats, [names.index(f) for f in feats], clf=clf)
        trees[tt.ftype] = tt
        rules = tree_rules(tt, u)
        assert len(rules) <= K
        tables.append((tt.ftype, rules, table_inputs(rules, u, tt), actions, [f'leaf {r["leaf"]}' for r in rules]))
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 't.dmn')
        write_dmn(path, 'selftest', tables, u)
        pol = DmnPolicy(path, u)
        for ftype, tt in trees.items():
            pred = [actions[tt.predict(x)] for x in X]
            got = [pol.action(ftype, x) for x in X]
            agree = np.mean([a == b for a, b in zip(pred, got)])
            print(f'{ftype}: {len(pol.tables[ftype]["rules"])} rules, DMN == sklearn on {agree:.2%} of {n}')
            assert agree == 1.0, ftype
        cfg = {'sla_alert': {'slack_threshold_h': 48},
               'recovery': {'allowed': {'outage_a': ['do_nothing', 'substitute', 'escalate'],
                                        'surge_b': ['do_nothing', 'retry', 'reassign', 'escalate']}},
               'training_cycle': {'cells': [['A', '2', None], ['B', '2', None]]},
               'scenarios': {'A': {'failure_type': 'outage_a', 'mechanism': 'outage',
                                   'blocks': {'work_items': ['W_Call after offers']}},
                             'B': {'failure_type': 'surge_b', 'mechanism': 'routing_surge', 'stage': 'validation',
                                   'exit': 'incomplete'}}}
        bp = os.path.join(d, 't.bpmn')
        write_bpmn(bp, 'selftest', cfg, 't.dmn')
        print(f'BPMN: {check_bpmn(bp)} ids, references resolve')
    print('selftest passed')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--selftest', action='store_true')
    if ap.parse_args().selftest:
        _selftest()
