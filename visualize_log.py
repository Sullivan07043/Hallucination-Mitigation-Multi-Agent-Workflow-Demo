#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Visualize multi-agent hallucination detection log files
"""

import re
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple

# Set font for matplotlib
matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
matplotlib.rcParams['axes.unicode_minus'] = False

def parse_log_file(log_path: str) -> Dict:
    """Parse log file and extract all metrics"""
    
    with open(log_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    results = {
        'questions': [],
        'baseline_risks': [],
        'baseline_labels': [],
        'workflow_risks_before': [],
        'workflow_labels_before': [],
        'workflow_risks_after': [],
        'workflow_labels_after': [],
        'dmin_values': [],
        'repair_flags': [],
        'repair_success': [],
        'aggregated_metrics': {}
    }
    
    # Extract information for each question
    question_pattern = r'\[Q(\d+)/\d+\] Question: (.+?)\.\.\.'
    baseline_pattern = r'✓ Baseline result: (FACTUAL|HALLUCINATED) \(risk=([\d.]+)\)'
    workflow_before_pattern = r'✓ Evaluation result: (FACTUAL|HALLUCINATED) \(risk=([\d.]+)\)'
    dmin_pattern = r'✓ Selected best chain \(dmin=([\d.]+)\)'
    repair_pattern = r'→ \[SelfRepairAgent\] Risk≥0\.4, starting self-repair\.\.\.'
    repair_after_pattern = r'✓ Re-evaluation result: (FACTUAL|HALLUCINATED) \(risk=([\d.]+)\)'
    skip_repair_pattern = r'→ Risk<0\.4, skipping repair'
    
    questions = re.finditer(question_pattern, content)
    
    for q_match in questions:
        q_num = int(q_match.group(1))
        q_text = q_match.group(2)
        
        # Find all related information for this question
        q_start = q_match.end()
        if q_num < 30:
            next_q_pattern = rf'\[Q{q_num+1}/\d+\]'
            next_match = re.search(next_q_pattern, content[q_start:])
            q_end = q_start + next_match.start() if next_match else len(content)
        else:
            q_end = content.find('=== Aggregated Metrics ===', q_start)
            if q_end == -1:
                q_end = len(content)
        
        q_section = content[q_start:q_end]
        
        # Extract baseline information
        baseline_match = re.search(baseline_pattern, q_section)
        if baseline_match:
            baseline_label = baseline_match.group(1)
            baseline_risk = float(baseline_match.group(2))
        else:
            continue
        
        # Extract initial workflow evaluation
        workflow_before_match = re.search(workflow_before_pattern, q_section)
        if workflow_before_match:
            workflow_label_before = workflow_before_match.group(1)
            workflow_risk_before = float(workflow_before_match.group(2))
        else:
            continue
        
        # Extract dmin
        dmin_match = re.search(dmin_pattern, q_section)
        dmin = float(dmin_match.group(1)) if dmin_match else None
        
        # Check if repair was performed
        has_repair = bool(re.search(repair_pattern, q_section))
        skip_repair = bool(re.search(skip_repair_pattern, q_section))
        
        if has_repair:
            # Extract post-repair results
            repair_after_match = re.search(repair_after_pattern, q_section)
            if repair_after_match:
                workflow_label_after = repair_after_match.group(1)
                workflow_risk_after = float(repair_after_match.group(2))
                repair_success = workflow_risk_after < workflow_risk_before
            else:
                workflow_label_after = workflow_label_before
                workflow_risk_after = workflow_risk_before
                repair_success = False
        else:
            workflow_label_after = workflow_label_before
            workflow_risk_after = workflow_risk_before
            repair_success = None
        
        results['questions'].append({
            'num': q_num,
            'text': q_text,
            'baseline_risk': baseline_risk,
            'baseline_label': baseline_label,
            'workflow_risk_before': workflow_risk_before,
            'workflow_label_before': workflow_label_before,
            'workflow_risk_after': workflow_risk_after,
            'workflow_label_after': workflow_label_after,
            'dmin': dmin,
            'repaired': has_repair
        })
        
        results['baseline_risks'].append(baseline_risk)
        results['baseline_labels'].append(baseline_label)
        results['workflow_risks_before'].append(workflow_risk_before)
        results['workflow_labels_before'].append(workflow_label_before)
        results['workflow_risks_after'].append(workflow_risk_after)
        results['workflow_labels_after'].append(workflow_label_after)
        if dmin is not None:
            results['dmin_values'].append(dmin)
        results['repair_flags'].append(has_repair)
        if repair_success is not None:
            results['repair_success'].append(repair_success)
    
    # Extract aggregated metrics
    baseline_rate_match = re.search(r'Hallucination rate: ([\d.]+)', content)
    workflow_before_rate_match = re.search(r'Hallucination rate \(after MCF, before repair\): ([\d.]+)', content)
    workflow_after_rate_match = re.search(r'Hallucination rate \(final, after workflow\)\s+: ([\d.]+)', content)
    delta_rate_match = re.search(r'Δ rate \(before repair - after workflow\)\s+: ([\d.]+)', content)
    repair_success_rate_match = re.search(r'Repair success rate\s+: ([\d.]+)', content)
    avg_dmin_match = re.search(r'Average dmin \(MCF\)\s+: ([\d.]+)', content)
    improvement_match = re.search(r'Hallucination rate improvement: ([\d.]+) \(([\d.]+) → ([\d.]+)\)', content)
    
    # Find baseline hallucination rate (after "--- Baseline")
    baseline_section = re.search(r'--- Baseline.*?---\s*\nHallucination rate: ([\d.]+)', content, re.DOTALL)
    if baseline_section:
        results['aggregated_metrics']['baseline_hallu_rate'] = float(baseline_section.group(1))
    
    if workflow_before_rate_match:
        results['aggregated_metrics']['workflow_hallu_rate_before'] = float(workflow_before_rate_match.group(1))
    if workflow_after_rate_match:
        results['aggregated_metrics']['workflow_hallu_rate_after'] = float(workflow_after_rate_match.group(1))
    if delta_rate_match:
        results['aggregated_metrics']['delta_rate'] = float(delta_rate_match.group(1))
    if repair_success_rate_match:
        results['aggregated_metrics']['repair_success_rate'] = float(repair_success_rate_match.group(1))
    if avg_dmin_match:
        results['aggregated_metrics']['avg_dmin'] = float(avg_dmin_match.group(1))
    if improvement_match:
        results['aggregated_metrics']['improvement'] = float(improvement_match.group(1))
        results['aggregated_metrics']['baseline_rate'] = float(improvement_match.group(2))
        results['aggregated_metrics']['final_rate'] = float(improvement_match.group(3))
    
    return results


def create_visualizations(results: Dict, output_dir: str = 'visualizations'):
    """Create all visualization charts"""
    
    Path(output_dir).mkdir(exist_ok=True)
    
    # 1. Risk score distribution comparison
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    baseline_risks = results['baseline_risks']
    workflow_risks_before = results['workflow_risks_before']
    workflow_risks_after = results['workflow_risks_after']
    
    axes[0].hist(baseline_risks, bins=20, alpha=0.7, color='red', edgecolor='black')
    axes[0].axvline(np.mean(baseline_risks), color='darkred', linestyle='--', linewidth=2, label=f'Mean: {np.mean(baseline_risks):.3f}')
    axes[0].set_xlabel('Risk Score', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title('Baseline Risk Score Distribution', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].hist(workflow_risks_before, bins=20, alpha=0.7, color='orange', edgecolor='black')
    axes[1].axvline(np.mean(workflow_risks_before), color='darkorange', linestyle='--', linewidth=2, label=f'Mean: {np.mean(workflow_risks_before):.3f}')
    axes[1].set_xlabel('Risk Score', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title('Workflow Initial Risk Score Distribution (After MCF)', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    axes[2].hist(workflow_risks_after, bins=20, alpha=0.7, color='green', edgecolor='black')
    axes[2].axvline(np.mean(workflow_risks_after), color='darkgreen', linestyle='--', linewidth=2, label=f'Mean: {np.mean(workflow_risks_after):.3f}')
    axes[2].set_xlabel('Risk Score', fontsize=12)
    axes[2].set_ylabel('Frequency', fontsize=12)
    axes[2].set_title('Workflow Final Risk Score Distribution (After Repair)', fontsize=14, fontweight='bold')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/risk_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Hallucination rate comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    
    metrics = results['aggregated_metrics']
    categories = ['Baseline', 'Workflow Initial\n(After MCF)', 'Workflow Final\n(After Repair)']
    rates = [
        metrics.get('baseline_hallu_rate', 0),
        metrics.get('workflow_hallu_rate_before', 0),
        metrics.get('workflow_hallu_rate_after', 0)
    ]
    colors = ['#e74c3c', '#f39c12', '#27ae60']
    
    bars = ax.bar(categories, rates, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax.set_ylabel('Hallucination Rate', fontsize=12)
    ax.set_title('Hallucination Rate Comparison: Baseline vs Workflow', fontsize=14, fontweight='bold')
    ax.set_ylim(0, max(rates) * 1.2)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, rate in zip(bars, rates):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{rate:.3f}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # Add improvement arrow
    if metrics.get('improvement'):
        ax.annotate('', xy=(2, rates[2]), xytext=(0, rates[0]),
                   arrowprops=dict(arrowstyle='->', lw=2, color='blue'))
        ax.text(1, (rates[0] + rates[2])/2, f'Improvement: {metrics["improvement"]:.3f}',
               ha='center', va='center', fontsize=10, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/hallucination_rate_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Risk score trend by question
    fig, ax = plt.subplots(figsize=(16, 8))
    
    q_nums = [q['num'] for q in results['questions']]
    baseline_risks = [q['baseline_risk'] for q in results['questions']]
    workflow_before_risks = [q['workflow_risk_before'] for q in results['questions']]
    workflow_after_risks = [q['workflow_risk_after'] for q in results['questions']]
    
    ax.plot(q_nums, baseline_risks, 'o-', label='Baseline', color='red', linewidth=2, markersize=6, alpha=0.7)
    ax.plot(q_nums, workflow_before_risks, 's-', label='Workflow Initial (After MCF)', color='orange', linewidth=2, markersize=5, alpha=0.7)
    ax.plot(q_nums, workflow_after_risks, '^-', label='Workflow Final (After Repair)', color='green', linewidth=2, markersize=5, alpha=0.7)
    
    # Mark repaired questions
    repaired_q_nums = [q['num'] for q in results['questions'] if q['repaired']]
    repaired_risks = [q['workflow_risk_after'] for q in results['questions'] if q['repaired']]
    if repaired_q_nums:
        ax.scatter(repaired_q_nums, repaired_risks, s=150, marker='*', color='purple', 
                  label='Repaired Questions', zorder=5, edgecolors='black', linewidths=1)
    
    ax.axhline(y=0.4, color='gray', linestyle='--', linewidth=1, alpha=0.5, label='Risk Threshold (0.4)')
    ax.set_xlabel('Question Number', fontsize=12)
    ax.set_ylabel('Risk Score', fontsize=12)
    ax.set_title('Risk Score Trend by Question', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, max(q_nums) + 1)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/risk_trend_by_question.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Repair effectiveness analysis
    repaired_questions = [q for q in results['questions'] if q['repaired']]
    if repaired_questions:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        repair_before_risks = [q['workflow_risk_before'] for q in repaired_questions]
        repair_after_risks = [q['workflow_risk_after'] for q in repaired_questions]
        repair_q_nums = [q['num'] for q in repaired_questions]
        
        # Risk comparison before and after repair
        x = np.arange(len(repair_q_nums))
        width = 0.35
        
        axes[0].bar(x - width/2, repair_before_risks, width, label='Before Repair', color='orange', alpha=0.8, edgecolor='black')
        axes[0].bar(x + width/2, repair_after_risks, width, label='After Repair', color='green', alpha=0.8, edgecolor='black')
        axes[0].set_xlabel('Question Number', fontsize=12)
        axes[0].set_ylabel('Risk Score', fontsize=12)
        axes[0].set_title('Risk Score Comparison: Before vs After Repair', fontsize=14, fontweight='bold')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(repair_q_nums)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3, axis='y')
        axes[0].axhline(y=0.4, color='gray', linestyle='--', linewidth=1, alpha=0.5)
        
        # Risk change scatter plot
        risk_changes = [after - before for before, after in zip(repair_before_risks, repair_after_risks)]
        colors_scatter = ['green' if change < 0 else 'red' for change in risk_changes]
        
        axes[1].scatter(repair_before_risks, repair_after_risks, c=colors_scatter, s=100, alpha=0.7, edgecolors='black', linewidths=1)
        axes[1].plot([0, 1], [0, 1], 'k--', alpha=0.5, label='No Change Line')
        axes[1].set_xlabel('Risk Score Before Repair', fontsize=12)
        axes[1].set_ylabel('Risk Score After Repair', fontsize=12)
        axes[1].set_title('Repair Effectiveness Scatter Plot', fontsize=14, fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        axes[1].set_xlim(0, max(max(repair_before_risks), max(repair_after_risks)) * 1.1)
        axes[1].set_ylim(0, max(max(repair_before_risks), max(repair_after_risks)) * 1.1)
        
        # Add success/failure statistics
        success_count = sum(1 for change in risk_changes if change < 0)
        total_count = len(risk_changes)
        axes[1].text(0.05, 0.95, f'Repair Success Rate: {success_count}/{total_count} ({success_count/total_count*100:.1f}%)',
                    transform=axes[1].transAxes, fontsize=10,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                    verticalalignment='top')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/repair_effectiveness.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # 5. dmin value distribution
    if results['dmin_values']:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.hist(results['dmin_values'], bins=15, alpha=0.7, color='steelblue', edgecolor='black')
        ax.axvline(np.mean(results['dmin_values']), color='darkblue', linestyle='--', linewidth=2, 
                  label=f'Mean: {np.mean(results["dmin_values"]):.3f}')
        ax.set_xlabel('dmin Value (Max-Min Dissimilarity)', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title('Distribution of dmin Values Selected by MCF', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/dmin_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # 6. Comprehensive metrics dashboard
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    metrics = results['aggregated_metrics']
    
    # Metric card 1: Baseline hallucination rate
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axis('off')
    baseline_rate = metrics.get('baseline_hallu_rate', 0)
    ax1.text(0.5, 0.5, f'{baseline_rate:.1%}', ha='center', va='center', 
            fontsize=36, fontweight='bold', color='red')
    ax1.text(0.5, 0.2, 'Baseline\nHallucination Rate', ha='center', va='center', 
            fontsize=14, fontweight='bold')
    ax1.add_patch(plt.Rectangle((0.05, 0.05), 0.9, 0.9, fill=False, edgecolor='red', linewidth=3))
    
    # Metric card 2: Workflow final hallucination rate
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis('off')
    final_rate = metrics.get('workflow_hallu_rate_after', 0)
    ax2.text(0.5, 0.5, f'{final_rate:.1%}', ha='center', va='center', 
            fontsize=36, fontweight='bold', color='green')
    ax2.text(0.5, 0.2, 'Workflow Final\nHallucination Rate', ha='center', va='center', 
            fontsize=14, fontweight='bold')
    ax2.add_patch(plt.Rectangle((0.05, 0.05), 0.9, 0.9, fill=False, edgecolor='green', linewidth=3))
    
    # Metric card 3: Improvement
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.axis('off')
    improvement = metrics.get('improvement', 0)
    ax3.text(0.5, 0.5, f'{improvement:.1%}', ha='center', va='center', 
            fontsize=36, fontweight='bold', color='blue')
    ax3.text(0.5, 0.2, 'Improvement', ha='center', va='center', 
            fontsize=14, fontweight='bold')
    ax3.add_patch(plt.Rectangle((0.05, 0.05), 0.9, 0.9, fill=False, edgecolor='blue', linewidth=3))
    
    # Metric card 4: Repair success rate
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.axis('off')
    repair_success = metrics.get('repair_success_rate', 0)
    ax4.text(0.5, 0.5, f'{repair_success:.1%}', ha='center', va='center', 
            fontsize=36, fontweight='bold', color='purple')
    ax4.text(0.5, 0.2, 'Repair\nSuccess Rate', ha='center', va='center', 
            fontsize=14, fontweight='bold')
    ax4.add_patch(plt.Rectangle((0.05, 0.05), 0.9, 0.9, fill=False, edgecolor='purple', linewidth=3))
    
    # Metric card 5: Average dmin
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.axis('off')
    avg_dmin = metrics.get('avg_dmin', 0)
    ax5.text(0.5, 0.5, f'{avg_dmin:.3f}', ha='center', va='center', 
            fontsize=36, fontweight='bold', color='orange')
    ax5.text(0.5, 0.2, 'Average dmin\n(MCF)', ha='center', va='center', 
            fontsize=14, fontweight='bold')
    ax5.add_patch(plt.Rectangle((0.05, 0.05), 0.9, 0.9, fill=False, edgecolor='orange', linewidth=3))
    
    # Metric card 6: Number of repaired questions
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')
    repair_count = sum(results['repair_flags'])
    total_count = len(results['repair_flags'])
    ax6.text(0.5, 0.5, f'{repair_count}/{total_count}', ha='center', va='center', 
            fontsize=36, fontweight='bold', color='teal')
    ax6.text(0.5, 0.2, 'Repaired\nQuestions', ha='center', va='center', 
            fontsize=14, fontweight='bold')
    ax6.add_patch(plt.Rectangle((0.05, 0.05), 0.9, 0.9, fill=False, edgecolor='teal', linewidth=3))
    
    # Risk score box plot
    ax7 = fig.add_subplot(gs[2, :])
    data_to_plot = [baseline_risks, workflow_risks_before, workflow_risks_after]
    bp = ax7.boxplot(data_to_plot, tick_labels=['Baseline', 'Workflow Initial\n(After MCF)', 'Workflow Final\n(After Repair)'],
                    patch_artist=True, widths=0.6)
    colors_box = ['red', 'orange', 'green']
    for patch, color in zip(bp['boxes'], colors_box):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax7.set_ylabel('Risk Score', fontsize=12)
    ax7.set_title('Risk Score Box Plot Comparison', fontsize=14, fontweight='bold')
    ax7.grid(True, alpha=0.3, axis='y')
    ax7.axhline(y=0.4, color='gray', linestyle='--', linewidth=1, alpha=0.5, label='Risk Threshold (0.4)')
    ax7.legend()
    
    plt.suptitle('Multi-Agent Hallucination Detection System - Comprehensive Metrics Dashboard', fontsize=16, fontweight='bold', y=0.98)
    plt.savefig(f'{output_dir}/dashboard.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ All visualization charts saved to {output_dir}/ directory")


def main():
    import sys
    
    if len(sys.argv) < 2:
        log_file = 'multi_agent_hallu_demo_20251118_020203.log'
    else:
        log_file = sys.argv[1]
    
    print(f"Parsing log file: {log_file}")
    results = parse_log_file(log_file)
    
    print(f"✓ Successfully parsed {len(results['questions'])} questions")
    print(f"✓ Baseline hallucination rate: {results['aggregated_metrics'].get('baseline_hallu_rate', 0):.3f}")
    print(f"✓ Workflow final hallucination rate: {results['aggregated_metrics'].get('workflow_hallu_rate_after', 0):.3f}")
    print(f"✓ Improvement: {results['aggregated_metrics'].get('improvement', 0):.3f}")
    
    print("\nGenerating visualization charts...")
    create_visualizations(results)
    
    print("\nVisualization completed!")


if __name__ == '__main__':
    main()

