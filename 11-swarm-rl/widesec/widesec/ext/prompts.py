"""The designs' instructions for external benchmarks.

These are the Wide SEC prompts (`widesec.agents`: TEAM, PROTOCOL, SPLIT_RULE, SPAWN_ROOT, SPAWN_RULE, SPAWN_PLAN,
TOOL_TIPS, CONTEXT_TIPS) with the unit of work changed: rows (entities) for table benchmarks such as WideSearch, and
leads (clues to resolve, candidate answers to check) for single-answer benchmarks such as BrowseComp-Plus. Structure,
order and the prompt-variant parts (`protocol`, `rule`, `tips2`, `spawnrule`, `spawnplan`, ...) are kept, so a design
runs with the best prompt it has on Wide SEC: talk3 = team3 + protocol_tips2, team3 = rule_tips2, spawn =
spawnrule_spawnplan_tips2, solo / solo120 = tips2.
"""

from __future__ import annotations

from ..agents import SOLO, Design, prompt_parts
from .core import SPAWN_MAX_AGENTS, SPAWN_MAX_DEPTH

# setup -> the prompt its trained checkpoint used (each run's summary.json); a setup is a design + prompt
BEST_PROMPT = {"solo": "tips2", "solo120": "tips2", "team2": "rule_tips2", "team3": "rule_tips2",
               "talk3": "protocol_tips2", "boss3": "lead_tips2", "spawn": "spawnrule_spawnplan_tips2",
               "spawnsize": "spawnsize_tips2"}
DESIGN_OF = {"talk3": "team3", "spawnsize": "spawn"}  # setup name -> widesec.agents.DESIGNS key


def setup(name: str) -> tuple[str, str]:
    """A matrix setup -> (design, prompt): talk3 is team3 with the talk protocol."""
    return DESIGN_OF.get(name, name), BEST_PROMPT.get(name, "tips2")



# lead + workers (boss3, prompt lead_tips2), per answer kind
BOSS = {
    "aggregate": "You are {me}, the lead of a team of {n} agents ({names}). Your job: find the complete list of entities the question covers, split them among the workers ({workers}) and post each worker's assignment on the board (post), then collect the values they post, compute the answer and store it with set_answer. Everyone shares one answer, graded after everyone has submitted.",
    "table": "You are {me}, the lead of a team of {n} agents ({names}). Your job: find the full list of rows the request covers, split them among the workers ({workers}) and post each worker's assignment on the board (post), then watch the table (read_table), fill gaps and fix errors yourself. Everyone writes to one shared table, graded after everyone has submitted.",
    "answer": "You are {me}, the lead of a team of {n} agents ({names}). Your job: list the question's clues, split them among the workers ({workers}) and post each worker's assignment on the board (post), then check the candidates they post and store the answer that fits every clue (set_answer). Everyone shares one answer, graded after everyone has submitted.",
    "list": "You are {me}, the lead of a team of {n} agents ({names}). Your job: list the search angles that can find answers, split them among the workers ({workers}) and post each worker's assignment on the board (post), then watch the answer list (read_answers), check answers and remove wrong ones. Everyone adds to one shared answer list, graded after everyone has submitted.",
}
WORKER = {
    "aggregate": "You are {me}, a worker in a team of {n} agents ({names}); {boss} is the lead and will post your assignment on the board. Read the board first (read_board), find the value for each entity assigned to you, post \"entity: value [document id]\" for each, and post when you are done or blocked. The lead computes the answer.",
    "table": "You are {me}, a worker in a team of {n} agents ({names}); {boss} is the lead and will post your assignment on the board. Read the board first (read_board), fill the cells for the rows assigned to you in the shared table, and post when you are done or blocked. Everyone writes to one shared table, graded after everyone has submitted.",
    "answer": "You are {me}, a worker in a team of {n} agents ({names}); {boss} is the lead and will post your assignment on the board. Read the board first (read_board), work on the clues assigned to you, post what you find (candidates, document ids), and post when you are done or blocked. The team's answer is graded after everyone has submitted.",
    "list": "You are {me}, a worker in a team of {n} agents ({names}); {boss} is the lead and will post your assignment on the board. Read the board first (read_board), search the angles assigned to you, add every answer you confirm (add_answers), and post when you are done or blocked. The answer list is graded after everyone has submitted.",
}
LEAD_RULE = {
    "aggregate": """How to lead:
1. Find the complete entity list first, then post the assignment at once, giving the entities to {workers} in turn (round robin), in one post such as "assign: agent2: A, C; agent3: B, D".
2. Do not research the assigned entities yourself. Watch the board, look up any entity a worker could not resolve, and check doubtful values.
3. When every entity has a value, compute the answer and store it with set_answer. Submit after the workers have.""",
    "table": """How to lead:
1. Find the full list of rows first, then post the assignment at once: sort the rows and give them to {workers} in turn (round robin), in one post such as "assign: agent2: Alpha, Gamma; agent3: Beta, Delta".
2. Do not research the assigned rows yourself. Then check the table as it fills: open the sources of doubtful values, fix wrong values and clear unsupported ones (value ""), and fill cells a worker left empty after it submits.
3. Post a correction when you fix something, so the workers do not repeat the mistake. Submit after the workers have.""",
    "answer": """How to lead:
1. List the question's clues first, then post the assignment at once, giving them to {workers} in turn (round robin), in one post such as "assign: agent2: clues 1, 3; agent3: clues 2, 4".
2. Do not research the assigned clues yourself. Then check the candidates the workers post: search for a document that confirms or rules out each one against the other clues, and store the answer that fits every clue with set_answer.
3. Post when a candidate is ruled out, so the workers do not chase it. Submit after the workers have.""",
    "list": """How to lead:
1. List the search angles first, then post the assignment at once, giving them to {workers} in turn (round robin), in one post such as "assign: agent2: angles 1, 3; agent3: angles 2, 4".
2. Do not search the assigned angles yourself. Then check the answer list as it grows: remove answers that do not fit the question, and search the angles a worker left undone after it submits.
3. Post a correction when you remove something, so the workers do not repeat the mistake. Submit after the workers have.""",
}

TEAM = {
    "aggregate": "You are {me}, one of {n} agents ({names}) working on the same question, which asks for one number computed over a complete set of entities (every item that meets the question's conditions). All of you share one answer (set_answer, read_answer) and a message board (post, read_board). Nobody is in charge: agree among yourselves how to split the work (for example, who checks which entities), avoid doing the same searches twice, and post every entity you confirm with its value and the document id. The answer is graded once, after everyone has submitted.",
    "list": "You are {me}, one of {n} agents ({names}) working on the same question, whose answer is a list of entities. All of you add to one shared answer list (add_answers, read_answers) and share a message board (post, read_board). Nobody is in charge: agree among yourselves how to split the work (for example, who searches which angle of the question: a sub-category, a period, a source that lists many answers), avoid running the same searches twice, and share what helps (good queries, pages that list several answers). The list is graded once, after everyone has submitted.",
    "table": "You are {me}, one of {n} agents ({names}) working on the same request. All of you write to one shared table (set_cells, read_table) and share a message board (post, read_board). Nobody is in charge: agree among yourselves how to split the work (for example, who takes which rows), avoid doing the same work twice, and share what helps (the row list, where values are found, formats). The table is graded once, after everyone has submitted.",
    "answer": "You are {me}, one of {n} agents ({names}) working on the same question. All of you share one answer (set_answer, read_answer) and a message board (post, read_board). Nobody is in charge: agree among yourselves how to split the work (for example, who takes which clues of the question), avoid doing the same searches twice, and share what helps (candidate answers, document ids, facts that rule a candidate in or out). The answer is graded once, after everyone has submitted.",
}

PROTOCOL = {
    "aggregate": """How to work as a team:
1. Start with read_board. If a teammate has posted a plan, follow it.
2. If there is no plan yet, find the complete list of entities the question covers, then post a plan that splits them, for example "plan: agent1 takes A, D; agent2 takes B, E; agent3 takes C, F". If two plans cross, follow the one from the lowest-numbered agent.
3. Work only on your own entities. For each, post "entity: value [document id]" as soon as you confirm it, and post any entity a teammate missed.
4. The lowest-numbered agent computes the answer from every value on the board (read_board with all=true) and stores it with set_answer; the others check it and post if a value is missing or wrong.""",
    "list": """How to work as a team:
1. Start with read_board. If a teammate has posted a plan, follow it.
2. If there is no plan yet, list the search angles that can find answers (sub-categories, periods, related entities, list pages), then post a plan that splits them, for example "plan: agent1 takes angles 1, 4; agent2 takes angles 2, 5; agent3 takes angles 3, 6". If two plans cross, follow the one from the lowest-numbered agent.
3. Work only on your own angles. Add every answer you confirm with add_answers as you find it. Post one short line when you finish an angle, or when you find something a teammate needs (a page that lists many answers, a better query).
4. Before you submit, read_board and read_answers, and remove answers you can rule out.""",
    "table": """How to work as a team:
1. Start with read_board. If a teammate has posted a plan, follow it.
2. If there is no plan yet, find the rows the request covers, then post a plan that splits them, for example "plan: agent1 takes rows A, B; agent2 takes rows C, D". If two plans cross, follow the one from the lowest-numbered agent.
3. Work only on your own rows. Post one short line when you finish them, or when you learn something a teammate needs (another row that belongs, where a value is reported, the format).
4. Before you submit, read_board and read_table, and fill cells your teammates left empty if you still have calls.""",
    "answer": """How to work as a team:
1. Start with read_board. If a teammate has posted a plan, follow it.
2. If there is no plan yet, list the question's clues (the separate facts the answer must satisfy), then post a plan that splits them, for example "plan: agent1 takes clues 1, 4; agent2 takes clues 2, 5; agent3 takes clues 3, 6". If two plans cross, follow the one from the lowest-numbered agent.
3. Work only on your own clues. Post one short line when you find a candidate answer, or when you learn something a teammate needs (a name, a date, a document id).
4. When a teammate posts a candidate, check it against your clues and post whether it fits. Before you submit, read_board and read_answer, and store the answer with set_answer once the clues agree.""",
}

SPLIT_RULE = {
    "aggregate": """How to work as a team:
1. Start with read_board. If a teammate has posted the entity list, use it.
2. If not, find the complete list of entities the question covers and post it sorted alphabetically, for example "list: A, B, C, D".
3. Split rule, no discussion needed: with {n} agents, agent K takes the entities at positions K, K+{n}, K+{n2}, ... of the list ({example}).
4. Work only on your own entities. For each, post "entity: value [document id]" as soon as you confirm it, and post any entity the list missed.
5. agent1 computes the answer from every value on the board (read_board with all=true) and stores it with set_answer; the others check it and post if a value is missing or wrong.""",
    "list": """How to work as a team:
1. Start with read_board. If a teammate has posted the numbered list of angles, use it.
2. If not, list the search angles that can find answers (sub-categories, periods, related entities, list pages) and post them numbered, for example "angles: 1 films of the 1950s; 2 films of the 1960s; 3 ...".
3. Split rule, no discussion needed: with {n} agents, agent K takes angles K, K+{n}, K+{n2}, ... ({example}).
4. Work only on your own angles. Add every answer you confirm with add_answers as you find it. Post one short line when you finish an angle, or when you find something a teammate needs (a page that lists many answers, a better query).
5. Before you submit, read_board and read_answers, and remove answers you can rule out.""",
    "table": """How to work as a team:
1. Start with read_board. If a teammate has posted the row list, use it.
2. If not, find the rows the request covers and post the list sorted alphabetically, for example "list: Alpha, Beta, Delta, Gamma".
3. Split rule, no discussion needed: with {n} agents, agent K takes the rows at positions K, K+{n}, K+{n2}, ... of the sorted list ({example}).
4. Work only on your own rows. Post one short line when you finish them, or when you learn something a teammate needs (another row that belongs, where a value is reported, the format).
5. Before you submit, read_board and read_table, and fill cells your teammates left empty if you still have calls.""",
    "answer": """How to work as a team:
1. Start with read_board. If a teammate has posted the numbered clue list, use it.
2. If not, number the question's clues and post them, for example "clues: 1 born in a coastal city; 2 debut novel in the 1990s; 3 ...".
3. Split rule, no discussion needed: with {n} agents, agent K takes clues K, K+{n}, K+{n2}, ... ({example}).
4. Work only on your own clues. Post one short line when you find a candidate answer, or when you learn something a teammate needs (a name, a date, a document id).
5. When a teammate posts a candidate, check it against your clues and post whether it fits. Before you submit, read_board and read_answer, and store the answer with set_answer once the clues agree.""",
}

SPAWN_ROOT = {
    "aggregate": "You are agent1. You can work alone or grow a team as the question needs: spawn starts a copy of you with a fresh context on entities you choose and hands it part of your research calls. The whole team shares {pool} research calls, all yours at the start, and one answer and message board. One agent can usually confirm 4 to 6 entities before its context or calls run out, so for a long set find the entity list first, keep a share for yourself and spawn copies for the rest, each with a short brief and enough calls (about 4 per entity). Copies can start copies of their own ({depth} levels below you at most, {cap} agents in all). Never give an entity to two agents. Every agent posts \"entity: value [document id]\" for each entity it confirms; you compute the answer from the board and store it with set_answer after the copies have posted.",
    "list": "You are agent1. You can work alone or grow a team as the question needs: spawn starts a copy of you with a fresh context on search angles you choose (a sub-category, a period, a source that lists many answers) and hands it part of your research calls. The whole team shares {pool} research calls, all yours at the start, and one answer list and message board. One agent can usually cover 2 or 3 angles before its context or calls run out, so for a question with many answers list the angles first, keep a share for yourself and spawn copies for the rest, each with a short brief and enough calls (about 8 per angle). Copies can start copies of their own ({depth} levels below you at most, {cap} agents in all). Never give an angle to two agents. Every agent adds the answers it confirms and submits when its share is done; the list is graded once, after every agent has submitted.",
    "table": "You are agent1. You can work alone or grow a team as the request needs: spawn starts a copy of you with a fresh context on rows you choose and hands it part of your research calls. The whole team shares {pool} research calls, all yours at the start, and one table and message board. One agent can usually finish 3 to 5 rows before its context or calls run out, so for a bigger request find the row list first, keep a share for yourself and spawn copies for the rest, each with a short brief and enough calls (about 8 per row). Copies can start copies of their own ({depth} levels below you at most, {cap} agents in all). Never give a row to two agents. Every agent writes its own cells and submits when its share is done; the table is graded once, after every agent has submitted.",
    "answer": "You are agent1. You can work alone or grow a team as the question needs: spawn starts a copy of you with a fresh context on leads you choose (clues to resolve, candidate answers to check) and hands it part of your research calls. The whole team shares {pool} research calls, all yours at the start, and one answer and message board. One agent can usually follow 2 or 3 leads before its context or calls run out, so for a hard question list its clues first, keep a share for yourself and spawn copies for the rest, each with a short brief and enough calls (about 10 per lead). Copies can start copies of their own ({depth} levels below you at most, {cap} agents in all). Never give a lead to two agents. Every agent posts what it finds and submits when its share is done; the answer is graded once, after every agent has submitted.",
}

SPAWN_CLONE = """You are {me}, a copy started by {parent} to work on part of a {what}, with a fresh context. Your {unit}: {items}. Brief from {parent}: {brief}
You have {calls} research calls. You share the team's {shared} and message board with the other agents. {job}{further}"""

CLONE_JOB = {
    "aggregate": "Find the value for your entities only, post \"entity: value [document id]\" for each as soon as you confirm it, and submit when your share is done; do not store an answer yourself.",
    "list": "Search your angles only, add every answer you confirm with add_answers, post pages a teammate could use, and submit when your share is done.",
    "table": "Fill the cells for your rows only, post anything a teammate needs, and submit when your share is done.",
             "answer": "Work on your leads only, post what you find (candidates, facts, document ids), store the answer with set_answer only if you are confident it fits every clue, and submit when your share is done."}

SPAWN_RULE = {
    "aggregate": """When to spawn:
1. If the question covers at most 4 entities, do it alone.
2. Otherwise find the entity list first (one or two searches), keep 3 or 4 entities for yourself and spawn one copy for each further group of 3 to 4, giving it 4 calls per entity and a brief that says which value to find and how it is phrased.
3. After spawning, work on your own group; read the board (all=true) before you compute and store the answer.""",
    "list": """When to spawn:
1. If one or two searches already show every answer, do it alone.
2. Otherwise list the search angles, keep one or two for yourself and spawn one copy for each further group of 1 or 2 angles, giving it 8 calls per angle and a brief that says what to look for and which queries worked.
3. After spawning, work on your own angles; read the board and read_answers before you submit.""",
    "table": """When to spawn:
1. If the request names or implies at most 3 rows, do it alone.
2. Otherwise find the row list first (one or two searches), keep 2 or 3 rows for yourself and spawn one copy for each further group of 2 to 3 rows, giving it 8 calls per row and a brief that says which values to find and where they are usually reported.
3. After spawning, work on your own group; read the board before you submit.""",
    "answer": """When to spawn:
1. If one or two searches find a candidate that fits every clue, verify it alone.
2. Otherwise split the clues (or the candidate answers) into groups of 1 or 2, keep one group for yourself and spawn one copy for each further group, giving it 10 calls per lead and a brief that states the clue and what would confirm it.
3. After spawning, work on your own group; read the board and read_answer before you submit.""",
}

SPAWN_PLAN = {
    "aggregate": """Your first steps, in this order:
1. One or two searches to list the entities the question covers.
2. If there are more than 4, split them into groups of 3 or 4 and call spawn once per group except the last, which you keep. For example: spawn(brief="find each one's year of birth; post entity: year [doc id]", leads=["Khrushchev", "Malenkov", "Stalin"], calls=12).
3. Then work on your own group, read the board (all=true), compute the answer and store it with set_answer.""",
    "list": """Your first steps, in this order:
1. One or two searches to see how the answers are spread; list the search angles.
2. If there are more than 2 angles, group them in ones or twos and call spawn once per group except the last, which you keep. For example: spawn(brief="find the films of the 1950s; filmography pages list them", leads=["1950s films"], calls=12).
3. Then work only on your own angles, add answers as you confirm them, and read the board before you submit.""",
    "table": """Your first steps, in this order:
1. One or two searches to list the rows the request covers.
2. If there are more than 3, split them into groups of 2 or 3 and call spawn once per group except the last, which you keep. For example: spawn(brief="founding year and headquarters of each: official site or Wikipedia infobox", rows=["Alpha", "Beta"], calls=16).
3. Then work only on your own group, and read the board before you submit.""",
    "answer": """Your first steps, in this order:
1. List the question's clues; one or two searches on the most specific one.
2. If no candidate fits every clue yet, split the other clues into groups of 1 or 2 and call spawn once per group except the last, which you keep. For example: spawn(brief="find the 1990s novel whose author was born in a coastal city; post title and author", leads=["clue 2: debut novel in the 1990s"], calls=10).
3. Then work only on your own group, store a candidate with set_answer once it fits the clues, and read the board before you submit.""",
}

SIZE = {
    "aggregate": "Plan the split from the question before you look for any value: find every entity it covers, count them (an entity usually takes 2 to 4 research calls) and compare with the {pool} calls you hold. One agent confirms about 5 entities before its context is full: give each copy a group it can finish, calls to match, and a brief naming the value to find. Keep a group for yourself.",
    "list": "Plan the split from the question before you search deeply: list the search angles that can find answers, judge how many answers each may hold, and compare with the {pool} calls you hold. One agent covers about 2 or 3 angles before its context is full: give each copy angles it can finish, calls to match, and a brief naming what to look for. Keep an angle for yourself.",
    "table": "Plan the split from the request before you look for any value: find every row the request covers, count the cells (rows x columns; a cell usually takes 1 to 3 research calls) and compare with the {pool} calls you hold. One agent fills about 10 cells before its context is full: give each copy a group of rows it can finish, calls to match, and a brief naming the values and where they are reported. Keep a group for yourself.",
        "answer": "Plan the split from the question before you search: list its clues, judge how many independent leads it needs, and compare with the {pool} calls you hold. One agent follows about 2 or 3 leads before its context is full: give each copy a lead it can finish, calls to match, and a brief naming what would confirm it. Keep a lead for yourself."}


def _split_rule(kind: str, k: int) -> str:
    noun = {"table": "rows", "answer": "clues", "list": "angles", "aggregate": "entities"}[kind]
    example = "; ".join(f"agent{i + 1}: {noun} {', '.join(str(i + 1 + j * k) for j in range(3))}, ..." for i in range(k))
    return SPLIT_RULE[kind].format(n=k, n2=2 * k, example=example)


def system_prompt(bench, design: Design, me: str, names: list[str], prompt: str = "base", spawn: dict | None = None) -> str:
    """As `widesec.agents.system_prompt`, for benchmark `bench` (its note, rules and tips; its kind sets the unit)."""
    parts = prompt_parts(prompt)
    kind = getattr(bench, "prompt_kind", bench.kind)  # the team texts; bench.kind sets the answer tools
    rules = bench.rules(design.turns)
    extra = []
    if (design.n == 1 or design.separate) and design.roles != "spawn":
        head = SOLO
    elif design.roles == "spawn":
        rules = bench.rules("your").replace("You have your tool calls", "Your research calls are limited (see above)")
        if spawn is None:
            head = SPAWN_ROOT[kind].format(pool=design.pool, depth=SPAWN_MAX_DEPTH, cap=SPAWN_MAX_AGENTS)
            if "spawnsize" in parts:
                extra.append(SIZE[kind].format(pool=design.pool))
            if "spawnrule" in parts:
                extra.append(SPAWN_RULE[kind])
            if "spawnplan" in parts:
                extra.append(SPAWN_PLAN[kind])
        else:
            further = (f" You may spawn copies for part of your {bench.unit} if they are too many for you."
                       if spawn.get("depth", 1) < SPAWN_MAX_DEPTH else "")
            head = SPAWN_CLONE.format(me=me, parent=spawn["parent"], unit=bench.unit, items="; ".join(spawn["items"]),
                                      what="request" if kind == "table" else "question",
                                      shared={"table": "table", "answer": "answer", "list": "answer list",
                                              "aggregate": "answer"}[kind],
                                      brief=spawn.get("brief") or "(none)", calls=spawn["calls"], job=CLONE_JOB[kind],
                                      further=further)
    elif design.roles == "boss":
        lead, workers = names[0], names[1:]
        if me == lead:
            head = BOSS[kind].format(me=me, n=design.n, names=", ".join(names), workers=", ".join(workers))
            if "lead" in parts:
                extra.append(LEAD_RULE[kind].format(workers=", ".join(workers)))
        else:
            head = WORKER[kind].format(me=me, n=design.n, names=", ".join(names), boss=lead)
    elif design.roles == "verify":
        raise ValueError(f"design {design.name}: the checker design is not ported to external benchmarks")
    else:
        head = TEAM[kind].format(me=me, n=design.n, names=", ".join(names))
        if "protocol" in parts:
            extra.append(PROTOCOL[kind])
        elif "rule" in parts:
            extra.append(_split_rule(kind, design.n))
    if "tips2" in parts:
        extra.append(bench.tool_tips + "\n" + bench.context_tips)
    elif "tips" in parts:
        extra.append(bench.tool_tips)
    return "\n\n".join([head, *extra, bench.note, rules])


def clone_prompt(bench, task: dict, info: dict) -> str:
    """A spawned copy's first message: its share, with the team's request only as context."""
    items = "; ".join(info["items"])
    if bench.kind == "table":
        return (f"Your share of the team's work: fill the columns below for these rows only, one row each: {items}. "
                f"Teammates handle every other row, so do not search for others.\nBrief from {info['parent']}: "
                f"{info.get('brief') or '(none)'}\n\n{bench.columns_help(task)}\n\nFor context, the team's full request: "
                f"{bench.question(task)}")
    return (f"Your share of the team's work: these leads only: {items}. Teammates handle the others.\nBrief from "
            f"{info['parent']}: {info.get('brief') or '(none)'}\n\nFor context, the team's full question:\n{bench.question(task)}")
