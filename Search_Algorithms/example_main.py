from Search_Algorithms.BFS.bfs import bfs
from Search_Algorithms.UCS.ucs import ucs
from env.env import play
from A_Star.astar import astar


if __name__ == "__main__":
    play('hard', astar, delay= 100)