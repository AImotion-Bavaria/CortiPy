"""Recover an ordered StimFreq list for offline CortiPy SSVEP analysis."""
import argparse
import json
import math
from pathlib import Path

import sstim
from rdflib import Graph, Namespace, RDFS
from rdflib.term import Identifier

STIM = Namespace(sstim.TERM_NAMESPACE + "#")
EX = Namespace(sstim.TERM_NAMESPACE + "/exposure#")
V = Namespace(sstim.TERM_NAMESPACE + "/vocab#")


def target_rates(graph: Graph, labels: list[str]) -> list[float]:
    """Read fixed luminance rates in explicit analysis order from one layout."""

    def one(subject: Identifier, key: Identifier) -> Identifier:
        values = list(graph.objects(subject, key))
        if len(values) != 1:
            raise ValueError(f"Expected one {key} on {subject}")
        return values[0]

    layouts = set(graph.subjects(STIM.hasStimulusChannel))
    if len(layouts) != 1:
        raise ValueError("Expected one target layout")
    rates = {}
    for channel in graph.objects(layouts.pop(), STIM.hasStimulusChannel):
        label = str(one(channel, RDFS.label))
        render = one(channel, STIM.hasSignalRendering)
        signal = one(render, STIM.rendersSignal)
        hz = float(one(signal, STIM.hzMin))
        if (
            not label.strip()
            or label in rates
            or one(channel, EX.perceivedModality) != EX.modalityVisual
            or one(render, STIM.rendersOntoParameter) != V.paramLuminance
            or one(render, STIM.hasRenderingMechanism) != V.mechanismDirectPresentation
            or not math.isfinite(hz)
            or hz <= 0
            or hz != float(one(signal, STIM.hzMax))
        ):
            raise ValueError(f"Expected a unique fixed-rate visual target: {label}")
        rates[label] = hz

    if len(labels) != len(rates) or set(labels) != set(rates):
        raise ValueError("Supply each target label exactly once")
    if len(set(rates.values())) != len(rates):
        raise ValueError("StimFreq alone cannot distinguish equal-rate targets")
    return [rates[label] for label in labels]


def main() -> None:
    """Print a Parameters fragment for manual review without editing a recording."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", type=Path)
    parser.add_argument("labels", nargs="+", help="Target labels, primary first")
    args = parser.parse_args()
    graph = Graph().parse(data=args.layout.read_bytes(), format="turtle")
    report = sstim.validate(graph, profile="full", version="0.22.0")
    if not report.ok:
        parser.error(str(report))
    try:
        rates = target_rates(graph, args.labels)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps({"StimFreq": rates}))


if __name__ == "__main__":
    main()
