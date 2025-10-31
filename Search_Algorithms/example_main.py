from Search_Algorithms.BFS.bfs import bfs
from Search_Algorithms.DLS.dls import dls
from Search_Algorithms.UCS.ucs import ucs
from A_Star.astar import astar
from env.env import play


if __name__ == "__main__":
    play('hard', astar, delay= 100)