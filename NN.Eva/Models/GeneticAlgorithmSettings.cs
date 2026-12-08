using System;

namespace NN.Eva.Models
{
    /// <summary>
    /// Settings of the genetic algorithm (TrainingAlgorithmType.GeneticAlg).
    /// A chromosome is all the weights and biases of the network. Every generation each chromosome gives a child:
    /// a crossover with a random partner (CrossoverChance) or a copy, in which every gene changes with GeneMutationChance
    /// by Gaussian noise with MutationStandardDeviation. Of the parents and the children the best
    /// PopulationSize − LuckersCount survive, plus LuckersCount random ones of the rest
    /// </summary>
    public class GeneticAlgorithmSettings
    {
        /// <summary>
        /// Number of chromosomes in the population. Default - 10
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">Less than 1</exception>
        public int PopulationSize
        {
            get { return populationSize; }
            set
            {
                if (value < 1)
                {
                    throw new ArgumentOutOfRangeException(nameof(value), value, "PopulationSize must be at least 1.");
                }

                populationSize = value;
            }
        }

        private int populationSize = 10;

        /// <summary>
        /// Number of random chromosomes in the first population; the others are the network from the memory file.
        /// Default - 5. Must not be greater than PopulationSize
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">Negative value</exception>
        public int RandomChromosomesCount
        {
            get { return randomChromosomesCount; }
            set
            {
                if (value < 0)
                {
                    throw new ArgumentOutOfRangeException(nameof(value), value, "RandomChromosomesCount must not be negative.");
                }

                randomChromosomesCount = value;
            }
        }

        private int randomChromosomesCount = 5;

        /// <summary>
        /// Number of "luckers": chromosomes that survive although they are not among the best (keep the diversity).
        /// Default - 3. Must be less than PopulationSize: the best chromosome always survives
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">Negative value</exception>
        public int LuckersCount
        {
            get { return luckersCount; }
            set
            {
                if (value < 0)
                {
                    throw new ArgumentOutOfRangeException(nameof(value), value, "LuckersCount must not be negative.");
                }

                luckersCount = value;
            }
        }

        private int luckersCount = 3;

        /// <summary>
        /// Chance that a child is a crossover of its parent with a random partner, not a copy of the parent. Default - 0.64
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">Not in [0, 1]</exception>
        public double CrossoverChance
        {
            get { return crossoverChance; }
            set
            {
                CheckChance(value, nameof(CrossoverChance));
                crossoverChance = value;
            }
        }

        private double crossoverChance = 0.64;

        /// <summary>
        /// Chance that a gene of a child mutates. Default - 0.05.
        /// The defaults of the mutation are chosen by experiment: with them a 2-23-15-1 network learns AND in 200 generations
        /// and XOR in 300 in 100 runs of 100
        /// (before, all the genes of 1% of the chromosomes mutated)
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">Not in [0, 1]</exception>
        public double GeneMutationChance
        {
            get { return geneMutationChance; }
            set
            {
                CheckChance(value, nameof(GeneMutationChance));
                geneMutationChance = value;
            }
        }

        private double geneMutationChance = 0.05;

        /// <summary>
        /// Standard deviation of the Gaussian noise added to a mutated gene. Default - 1.0
        /// (before, uniform noise in [-10, 10) whatever the scale of the weights)
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">Negative value or not a finite number</exception>
        public double MutationStandardDeviation
        {
            get { return mutationStandardDeviation; }
            set
            {
                if (!(value >= 0) || double.IsInfinity(value))
                {
                    throw new ArgumentOutOfRangeException(nameof(value), value, "MutationStandardDeviation must be a non-negative finite number.");
                }

                mutationStandardDeviation = value;
            }
        }

        private double mutationStandardDeviation = 1.0;

        /// <summary>
        /// Part of the population replaced by random chromosomes in a "cataclysm": when the error of the best chromosome
        /// has not changed for most of the last 100 generations. The best chromosome is never replaced. Default - 0.6
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">Not in [0, 1]</exception>
        public double CataclysmPercent
        {
            get { return cataclysmPercent; }
            set
            {
                CheckChance(value, nameof(CataclysmPercent));
                cataclysmPercent = value;
            }
        }

        private double cataclysmPercent = 0.6;

        /// <summary>
        /// Seed of the random numbers of the algorithm. Default - null: a random seed;
        /// set a value to get the same result on every run with the same memory file
        /// </summary>
        public int? Seed { get; set; }

        /// <summary>
        /// Checks the settings that depend on each other; null - they are valid
        /// </summary>
        internal string GetInconsistency()
        {
            if (RandomChromosomesCount > PopulationSize)
            {
                return $"RandomChromosomesCount ({RandomChromosomesCount}) must not be greater than PopulationSize ({PopulationSize}).";
            }

            if (LuckersCount >= PopulationSize)
            {
                return $"LuckersCount ({LuckersCount}) must be less than PopulationSize ({PopulationSize}).";
            }

            return null;
        }

        private static void CheckChance(double value, string name)
        {
            if (!(value >= 0 && value <= 1))
            {
                throw new ArgumentOutOfRangeException(name, value, name + " must be in [0, 1].");
            }
        }
    }
}
