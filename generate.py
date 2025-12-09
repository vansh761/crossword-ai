import sys
import copy
from collections import deque

from crossword import *


class CrosswordCreator():
    def __init__(self, crossword):
        """
        Create new CSP crossword generator.
        """
        self.crossword = crossword
        self.domains = {
            var: self.crossword.words.copy()
            for var in self.crossword.variables
        }

    def letter_grid(self, assignment):
        """
        Return 2D array representing a given assignment.
        """
        letters = [
            [None for _ in range(self.crossword.width)]
            for _ in range(self.crossword.height)
        ]
        for variable, word in assignment.items():
            direction = variable.direction
            for k in range(len(word)):
                i = variable.i + (k if direction == Variable.DOWN else 0)
                j = variable.j + (k if direction == Variable.ACROSS else 0)
                letters[i][j] = word[k]
        return letters

    def print(self, assignment):
        """
        Print crossword assignment to the terminal.
        """
        letters = self.letter_grid(assignment)
        for i in range(self.crossword.height):
            for j in range(self.crossword.width):
                if self.crossword.structure[i][j]:
                    print(letters[i][j] or " ", end="")
                else:
                    print("█", end="")
            print()

    def save(self, assignment, filename):
        """
        Save crossword assignment to an image file.
        """
        from PIL import Image, ImageDraw, ImageFont
        cell_size = 100
        cell_border = 2
        interior_size = cell_size - 2 * cell_border
        letters = self.letter_grid(assignment)

        # Create a blank canvas
        img = Image.new(
            "RGBA",
            (self.crossword.width * cell_size,
             self.crossword.height * cell_size),
            "black"
        )
        font = ImageFont.truetype("assets/fonts/OpenSans-Regular.ttf", 80)
        draw = ImageDraw.Draw(img)

        for i in range(self.crossword.height):
            for j in range(self.crossword.width):

                rect = [
                    (j * cell_size + cell_border,
                     i * cell_size + cell_border),
                    ((j + 1) * cell_size - cell_border,
                     (i + 1) * cell_size - cell_border)
                ]
                if self.crossword.structure[i][j]:
                    draw.rectangle(rect, fill="white")
                    if letters[i][j]:
                        _, _, w, h = draw.textbbox((0, 0), letters[i][j], font=font)
                        draw.text(
                            (rect[0][0] + ((interior_size - w) / 2),
                             rect[0][1] + ((interior_size - h) / 2) - 10),
                            letters[i][j], fill="black", font=font
                        )

        img.save(filename)

    def solve(self):
        """
        Enforce node and arc consistency, and then solve the CSP.
        """
        self.enforce_node_consistency()
        self.ac3()
        return self.backtrack(dict())

    # ---- Node consistency ----
    def enforce_node_consistency(self):
        """
        Update self.domains so that each variable is node-consistent:
        remove any words from a variable's domain that don't match its length.
        """
        for var in list(self.domains.keys()):
            remove = set()
            for word in set(self.domains[var]):
                if len(word) != var.length:
                    remove.add(word)
            for word in remove:
                self.domains[var].remove(word)

    # ---- Revise ----
    def revise(self, x, y):
        """
        Make variable x arc-consistent with y.
        Remove values from self.domains[x] that have no possible match in self.domains[y].
        Return True if any revision was made; otherwise False.
        """
        revised = False
        overlap = self.crossword.overlaps.get((x, y))
        if overlap is None:
            return False

        i, j = overlap
        removals = set()
        for word_x in set(self.domains[x]):
            match_found = False
            for word_y in self.domains[y]:
                if word_x[i] == word_y[j]:
                    match_found = True
                    break
            if not match_found:
                removals.add(word_x)

        if removals:
            for w in removals:
                self.domains[x].remove(w)
            revised = True

        return revised

    # ---- AC-3 ----
    def ac3(self, arcs=None):
        """
        Enforce arc consistency using AC-3.
        If arcs is None, initialize queue with all arcs (x,y) where overlap exists.
        Returns False if any domain is emptied; True otherwise.
        """
        queue = deque()
        if arcs is None:
            for x in self.crossword.variables:
                for y in self.crossword.neighbors(x):
                    queue.append((x, y))
        else:
            for arc in arcs:
                queue.append(arc)

        while queue:
            x, y = queue.popleft()
            if self.revise(x, y):
                if not self.domains[x]:
                    return False
                for z in self.crossword.neighbors(x):
                    if z != y:
                        queue.append((z, x))
        return True

    # ---- Assignment completeness ----
    def assignment_complete(self, assignment):
        """
        Return True if assignment assigns a value to every variable.
        """
        return len(assignment) == len(self.crossword.variables)

    # ---- Consistency check ----
    def consistent(self, assignment):
        """
        Return True if assignment is consistent:
        - each assigned word matches the variable length,
        - all assigned words are unique,
        - no conflicting letters on overlaps between any pair of assigned neighbors.
        """
        # Check length constraint and uniqueness
        words = []
        for var, word in assignment.items():
            if len(word) != var.length:
                return False
            words.append(word)
        if len(words) != len(set(words)):
            return False

        # Check overlaps
        for v1 in assignment:
            for v2 in self.crossword.neighbors(v1):
                if v2 in assignment:
                    overlap = self.crossword.overlaps.get((v1, v2))
                    if overlap is not None:
                        i, j = overlap
                        if assignment[v1][i] != assignment[v2][j]:
                            return False
        return True

    # ---- Order domain values (least-constraining value heuristic) ----
    def order_domain_values(self, var, assignment):
        """
        Return values in domain[var] ordered by least-constraining heuristic:
        values that eliminate the fewest choices for neighbors come first.
        """
        def count_eliminated(value):
            eliminated = 0
            for neighbor in self.crossword.neighbors(var):
                if neighbor in assignment:
                    continue
                overlap = self.crossword.overlaps.get((var, neighbor))
                if overlap is None:
                    continue
                i, j = overlap
                for w in self.domains[neighbor]:
                    if value[i] != w[j]:
                        eliminated += 1
            return eliminated

        return sorted(list(self.domains[var]), key=count_eliminated)

    # ---- Select unassigned variable (MRV then degree heuristic) ----
    def select_unassigned_variable(self, assignment):
        """
        Choose an unassigned variable with the fewest remaining values (MRV).
        Break ties by choosing variable with highest degree (most neighbors).
        """
        unassigned = [v for v in self.crossword.variables if v not in assignment]
        # Sort by (domain size, -degree) so smallest domain and then largest degree
        def sort_key(v):
            return (len(self.domains[v]), -len(self.crossword.neighbors(v)))
        unassigned.sort(key=sort_key)
        return unassigned[0] if unassigned else None

    # ---- Backtracking search with optional inference (AC-3) ----
    def backtrack(self, assignment):
        """
        Backtracking search to find a complete, consistent assignment.
        Uses MRV/degree for variable selection and least-constraining values.
        Performs inference by temporarily enforcing AC-3 after assigning a value.
        """
        if self.assignment_complete(assignment):
            return assignment

        var = self.select_unassigned_variable(assignment)
        if var is None:
            return None

        for value in self.order_domain_values(var, assignment):
            new_assignment = dict(assignment)
            new_assignment[var] = value

            if self.consistent(new_assignment):
                domains_backup = copy.deepcopy(self.domains)
                # assign value to var in domains
                self.domains[var] = {value}

                # inference: enforce arc consistency starting from arcs (neighbors, var)
                arcs = [(neighbor, var) for neighbor in self.crossword.neighbors(var)]
                if self.ac3(arcs=arcs):
                    result = self.backtrack(new_assignment)
                    if result is not None:
                        return result

                # restore domains
                self.domains = domains_backup

        return None


def main():
    # Check usage
    if len(sys.argv) not in [3, 4]:
        sys.exit("Usage: python generate.py structure words [output]")

    # Parse command-line arguments
    structure = sys.argv[1]
    words = sys.argv[2]
    output = sys.argv[3] if len(sys.argv) == 4 else None

    # Generate crossword
    crossword = Crossword(structure, words)
    creator = CrosswordCreator(crossword)
    assignment = creator.solve()

    # Print result
    if assignment is None:
        print("No solution.")
    else:
        creator.print(assignment)
        if output:
            creator.save(assignment, output)


if __name__ == "__main__":
    main()
