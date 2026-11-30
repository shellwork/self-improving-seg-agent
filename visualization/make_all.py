"""Regenerate every presentation figure into visualization/figures/.

  conda activate cellagent
  cd visualization && python make_all.py
"""
import plot_agent_round
import plot_error_types
import plot_iteration
import plot_main_results
import plot_pipeline
import plot_qualitative
import plot_task

if __name__ == "__main__":
    plot_task.main()
    plot_pipeline.main()
    plot_agent_round.main()
    plot_main_results.main()
    plot_iteration.main()
    plot_error_types.main()
    plot_qualitative.main()
