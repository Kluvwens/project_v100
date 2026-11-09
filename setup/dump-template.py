# Print a ComfyUI UI-format workflow template compactly: nodes, widget values, links,
# including nodes inside subgraphs (definitions.subgraphs).
import json
import sys

wf = json.load(open(sys.argv[1]))


def dump(graph, label):
    print(f"=== {label}")
    for n in graph.get("nodes", []):
        ins = [(i.get("name"), i.get("link")) for i in n.get("inputs", []) or []]
        outs = [(o.get("name"), o.get("links")) for o in n.get("outputs", []) or []]
        print(f"[{n['id']}] {n['type']} mode={n.get('mode', 0)} title={n.get('title')!r}")
        print(f"    widgets={n.get('widgets_values')}")
        print(f"    in={ins}")
        print(f"    out={outs}")
    print("links:", graph.get("links"))
    for k in ("inputs", "outputs"):
        if k in graph:
            print(k, [(x.get("name"), x.get("linkIds")) for x in graph[k]])


dump(wf, "top")
for sg in wf.get("definitions", {}).get("subgraphs", []):
    dump(sg, f"subgraph {sg.get('id')} {sg.get('name')}")
