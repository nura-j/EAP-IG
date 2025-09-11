import os
import json
from functools import partial
from typing import Dict, List, Any, Optional

# Import from your existing EAP library
from .graph import Graph
from .attribute import attribute
from .evaluate import evaluate_graph, evaluate_baseline

from .config import EAPConfig
from .cnp import CNPDataset, cnp_metric
from .visualization import EAPVisualizer


class EAPAnalyzer:
    """EAP analysis following TRACE conventions"""

    def __init__(self, config: Optional[EAPConfig] = None):
        self.config = config or EAPConfig()
        self.device = self.config.device

        # Initialize visualizer
        self.visualizer = EAPVisualizer(
            self.config.log_dir, self.config
        ) if self.config.log_dir else None

        # Storage for results
        self.cnp_dataset = None

    def load_cnp_dataset(self, tokenizer):
        """Load CNP dataset if path provided"""
        if self.config.cnp_dataset_path:
            with open(self.config.cnp_dataset_path, 'r') as f:
                intervention_data = json.load(f)
            self.cnp_dataset = CNPDataset(intervention_data, tokenizer, self.config)
            print(f"Loaded CNP dataset with {len(self.cnp_dataset)} examples")
        else:
            print("No CNP dataset path provided - using batch data for EAP analysis")

    def analyze(self, model, batch_loader, tokenizer=None, model_name: str = "") -> Dict[str, Any]:
        """
        Run EAP analysis on model

        Args:
            model: The transformer model
            batch_loader: Data loader (for TRACE compatibility, but CNP dataset preferred)
            tokenizer: Tokenizer for CNP dataset
            model_name: Name for result storage

        Returns:
            Dictionary with EAP analysis results
        """
        print(f"Running EAP analysis with method: {self.config.method}")

        # Load CNP dataset if available
        if tokenizer and not self.cnp_dataset:
            self.load_cnp_dataset(tokenizer)

        # Use CNP dataset if available, otherwise fall back to batch_loader
        if self.cnp_dataset:
            dataloader = self.cnp_dataset.to_dataloader()
            print(f"Using CNP dataset with {len(self.cnp_dataset)} examples")
        else:
            dataloader = batch_loader
            print("Using provided batch loader for EAP analysis")

        # Create computational graph
        graph = Graph.from_model(model)

        # Run EAP attribution
        attribute(
            model, graph, dataloader,
            partial(cnp_metric, loss=True, mean=True),
            method=self.config.method,
            ig_steps=self.config.ig_steps
        )

        # Apply top-k selection
        graph.apply_topn(self.config.top_k, True)

        # Evaluate performance
        baseline_performance = evaluate_baseline(
            model, dataloader, partial(cnp_metric, loss=False, mean=False)
        ).mean().item()

        circuit_performance = evaluate_graph(
            model, graph, dataloader, partial(cnp_metric, loss=False, mean=False)
        ).mean().item()

        # Calculate faithfulness
        faithfulness = circuit_performance / baseline_performance if baseline_performance != 0 else 0

        # Extract circuit information  
        results = {
            "method": self.config.method,
            "top_k": self.config.top_k,
            "baseline_performance": baseline_performance,
            "circuit_performance": circuit_performance,
            "faithfulness": faithfulness,
            "num_edges_in_circuit": sum(1 for edge in graph.edges.values() if edge.in_graph),
            "num_nodes_in_circuit": sum(1 for node in graph.nodes.values() if node.in_graph),
        }

        # Save graphs if requested
        if self.config.save_graphs and self.config.log_dir:
            self._save_graphs(graph, model_name)

        return results

    def _save_graphs(self, graph, model_name: str):
        """Save EAP graphs using existing EAP library functions"""
        graph_dir = os.path.join(self.config.log_dir, 'eap_graphs')
        os.makedirs(graph_dir, exist_ok=True)

        if self.config.save_json:
            json_path = os.path.join(graph_dir, f'{model_name}_graph.json')
            graph.to_json(json_path)

        if self.config.save_pt:
            pt_path = os.path.join(graph_dir, f'{model_name}_graph.pt')
            graph.to_pt(pt_path)