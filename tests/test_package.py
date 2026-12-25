from importlib.metadata import version

import trip_planner


def test_package_version():
    assert trip_planner.__version__ == version("trip-planner")


def test_crewai_core_imports():
    from crewai import Agent, Task, Crew, Process, LLM
    from crewai.flow.flow import Flow, start, listen, router
    from crewai.tools import BaseTool, tool

    assert Agent is not None
    assert Task is not None
    assert Crew is not None
    assert Process is not None
    assert LLM is not None
    assert Flow is not None
    assert callable(start)
    assert callable(listen)
    assert callable(router)
    assert BaseTool is not None
    assert callable(tool)