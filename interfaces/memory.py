import abc
from enum import Flag, auto
from typing import List


class Memory_Operation_Type(Flag):
    IDLE = 0  # no operation
    RESET = auto()
    FETCH = auto()
    CACHE = auto()


class Memory(abc.ABC):

    @abc.abstractmethod
    def operate(self, tuple_record, operation: List[Memory_Operation_Type], index: List[int]=None, replace_all_index: List[bool]=None):
        pass


class Graph_Memory_Operation_Type(Flag):
    IDLE = 0
    RESET = auto()
    CREATE = auto()
    WRITE = auto()
    MOVE = auto()
    LINK = auto()
    ROTATE = auto()
    NAVIGATE = auto()
    UNLINK = auto()


class Graph_Memory:
    def write(self, batch_indices, write_value):
        pass

    def move(self, batch_indices, next_edge):
        pass

    def create(self, batch_indices, write_value):
        pass

    def link(self, batch_indices, edge_1, edge_2):
        pass

    def rotate(self, batch_indices, edge_1, edge_2):
        pass

    def unlink(self, batch_indices, edge_1):
        pass

    def navigate(self, batch_indices, write_value, edge_1, edge_2):
        pass

    def reset(self, batch_indices):
        pass

    def get_cause_times(self):
        pass

    def reset_timestamp(self):
        pass


class Fact_Memory_Operation_Type(Flag):
    IDLE = 0
    DONE = auto()
    BACK = auto()
    FORWARD = auto()
    RESET = auto()
    WRITE = auto()  # the env produced a new fact this step; composes with the head ops


class Fact_Memory:

    def read(self):
        """returns (facts (B, W, fact_dim), valid (B, W) bool, ages (B, W) int) of the window ending at the head"""
        pass

    def peek(self, operations):
        """returns, per head op, read() of the window it would show if executed now; the state is unchanged"""
        pass

    def execute(self, operations, write_value, cause_time):
        pass

    def reset(self, batch_indices):
        pass

    def get_cause_times(self):
        """returns (B, 1): the earliest stamp the head has read to produce the current step's action"""
        pass

    def reset_timestamp(self):
        pass

    def read_cache(self):
        pass

    def write_cache(self, values, mask=None):
        pass

    def clear_cache(self):
        pass