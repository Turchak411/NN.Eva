using System;
using System.Globalization;
using System.Linq;
using System.Collections.Generic;
using System.Threading;
using NN.Eva.Models;
using NN.Eva.Services;

namespace NN.Eva.Core.GeneticAlgorithm
{
    /// <summary>
    /// Training by the genetic algorithm (see GeneticAlgorithmSettings). The error of a chromosome is the error of its network
    /// on the training set (FitnessEvaluator.CalculateError), the lower the better. The best chromosome always survives,
    /// and the best one found is saved to the memory file. Will be internal in 2.0
    /// </summary>
    [Obsolete("GeneticAlgorithmTeacher will be internal in 2.0: use ServiceEvaNN.Train with TrainingAlgorithmType.GeneticAlg and TrainingConfiguration.GeneticAlgorithmSettings. See docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
    public class GeneticAlgorithmTeacher
    {
        public List<double[]> InputDatasets { get; set; }

        public List<double[]> OutputDatasets { get; set; }

        public NetworkStructure NetworkStructure { get; set; }

        /// <summary>
        /// Settings of the algorithm (before, they were constants in the code)
        /// </summary>
        /// <exception cref="ArgumentNullException">Null value</exception>
        public GeneticAlgorithmSettings Settings
        {
            get { return _settings; }
            set { _settings = value ?? throw new ArgumentNullException(nameof(value)); }
        }

        private GeneticAlgorithmSettings _settings = new GeneticAlgorithmSettings();

        /// <summary>
        /// Number of last generations checked for a stagnation of the error (see IsPopulationDegenerated)
        /// </summary>
        private const int StagnationTraceLength = 100;

        #region State kept between StartTraining calls

        /// <summary>
        /// Population after the last StartTraining call, the best chromosome first: the next call continues with it
        /// (before, every part of training started with a new population from the memory file)
        /// </summary>
        private List<List<double>> _population;

        /// <summary>
        /// Memory file and structure the population belongs to: another file or structure starts a new population
        /// </summary>
        private string _populationMemoryPath;

        private NetworkStructure _populationNetworkStructure;

        /// <summary>
        /// The best chromosome found and its error (before, the first chromosome of the last population was saved,
        /// which after a "cataclysm" was a random one)
        /// </summary>
        private List<double> _bestChromosome;

        private double _bestFitness;

        /// <summary>
        /// Errors of the best chromosomes of the last generations
        /// </summary>
        private readonly List<double> _fitnessValuesTrace = new List<double>();

        private int _generationNumber;

        /// <summary>
        /// One generator for the whole training (before, a new one with the seed DateTime.Now.Millisecond in every method)
        /// </summary>
        private Random _random;

        #endregion

        /// <summary>
        /// Training: the population is created from the memory file, the best network is saved to the same file.
        /// The next call with the same memory file and structure continues with the population of this call,
        /// so training split into parts goes as one training. The progress is printed every 100 generations.
        /// The lengths of the input vectors are checked once before the training
        /// </summary>
        /// <param name="iterationCount">Number of generations</param>
        /// <param name="memoryPath">Full path of the network's memory file</param>
        public void StartTraining(int iterationCount, string memoryPath)
        {
            int startIteration = IsPopulationOf(memoryPath) ? _generationNumber : 0;

            Train(startIteration, iterationCount, memoryPath,
                  new TrainingProgressReporter(TrainingAlgorithmType.GeneticAlg, 100, startIteration + iterationCount - 1, null));
        }

        /// <summary>
        /// Training (see StartTraining(iterationCount, memoryPath))
        /// </summary>
        /// <param name="iterationCount">Number of generations</param>
        /// <param name="unsafeMode">Ignored: the lengths of the input vectors are always checked, once before the training
        /// (before, true turned the check off)</param>
        /// <param name="memoryPath">Full path of the network's memory file</param>
        [Obsolete("unsafeMode is ignored: the lengths of the input vectors are always checked, once before the training. Use StartTraining(iterationCount, memoryPath). Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public void StartTraining(int iterationCount, bool unsafeMode, string memoryPath)
        {
            StartTraining(iterationCount, memoryPath);
        }

        /// <summary>
        /// Parameters of the best network saved by the last successful Train call (null - none):
        /// the trained network goes to BProp in memory, not through the memory file
        /// </summary>
        internal NetworkParameters LastSavedParameters { get; private set; }

        /// <summary>
        /// Training with the progress reported by the reporter; the generations are reported
        /// as iterations startIteration, startIteration + 1...
        /// False - the training data or the settings are wrong (the reason is logged), the memory file is not changed
        /// </summary>
        /// <param name="initialParameters">Network a new population starts from; null - the network in the memory file
        /// (as StartTraining does). Not used when the call continues the population of the previous one</param>
        /// <param name="cancellationToken">Checked before every generation: OperationCanceledException, the memory file is not changed
        /// and the next call starts a new population</param>
        internal bool Train(int startIteration, int iterationCount, string memoryPath, TrainingProgressReporter progressReporter,
                            NetworkParameters initialParameters = null, CancellationToken cancellationToken = default(CancellationToken))
        {
            LastSavedParameters = null;

            if (!CanTrain())
            {
                return false;
            }

            if (!IsPopulationOf(memoryPath))
            {
                // Chromosome in NN context = network's weights and biases in row.
                // InvalidDataException if the memory file does not match the format or the structure, ArgumentException - the parameters:
                initialParameters?.CheckMatches(NetworkStructure);

                _random = RandomFactory.Create(Settings.Seed);
                _population = GenerateExistentPopulation(initialParameters?.ToVector() ?? Chromosome.Load(memoryPath, NetworkStructure));
                _populationMemoryPath = memoryPath;
                _populationNetworkStructure = NetworkStructure;
                _bestChromosome = null;
                _bestFitness = double.PositiveInfinity;
                _fitnessValuesTrace.Clear();
                _generationNumber = 0;
            }

            for (int i = 0; i < iterationCount; i++)
            {
                if (cancellationToken.IsCancellationRequested)
                {
                    // The population of a broken off training is not continued:
                    _population = null;
                    throw new OperationCanceledException(cancellationToken);
                }

                double generationBestFitness = DoGeneration();

                // Trace of the best errors (before, of the average ones, and the log called it "learning rate"):
                _fitnessValuesTrace.Add(generationBestFitness);

                if (_fitnessValuesTrace.Count > StagnationTraceLength)
                {
                    _fitnessValuesTrace.RemoveAt(0);
                }

                // The error is Σ(right answer − output)² / examples count; the progress shows a half of it, as RProp:
                progressReporter.Report(startIteration + i, generationBestFitness / 2);

                // Cataclysm:
                if (_fitnessValuesTrace.Count == StagnationTraceLength && IsPopulationDegenerated(_fitnessValuesTrace))
                {
                    int replacedCount = DoCataclysm(_population, Settings.CataclysmPercent);

                    Logger.Info("=========================\n" +
                                "Corrective \"cataclysm\"!\n" +
                                $"Removed: {replacedCount}\n" +
                                "=========================");

                    // Clear values trace for avoid multiple cataclysms by old data:
                    _fitnessValuesTrace.Clear();
                }

                _generationNumber++;
            }

            // Saving the best network found to the memory file (the trained biases too; before, every bias was overwritten by 0.5 and -1):
            NetworkParameters bestParameters = NetworkParameters.FromVector(_bestChromosome ?? _population[0], NetworkStructure);
            bestParameters.Save(memoryPath);

            LastSavedParameters = bestParameters;

            return true;
        }

        private bool IsPopulationOf(string memoryPath)
        {
            return _population != null &&
                   _population.Count == Settings.PopulationSize &&
                   _populationMemoryPath == memoryPath &&
                   ReferenceEquals(_populationNetworkStructure, NetworkStructure);
        }

        /// <summary>
        /// Checking the settings and the lengths of the input vectors once, not for every chromosome
        /// (before, the lengths were not checked in the "unsafe mode")
        /// </summary>
        private bool CanTrain()
        {
            string settingsError = Settings.GetInconsistency();

            if (settingsError != null)
            {
                Logger.LogError(ErrorType.TrainError, "GeneticAlgorithmTeacher: " + settingsError);
                return false;
            }

            if (InputDatasets == null || OutputDatasets == null || InputDatasets.Count == 0 || InputDatasets.Count != OutputDatasets.Count)
            {
                Logger.LogError(ErrorType.SetMissing, "GeneticAlgorithmTeacher: the training sets are missing or their sizes differ!");
                return false;
            }

            foreach (double[] inputSet in InputDatasets)
            {
                if (inputSet == null || inputSet.Length != NetworkStructure.InputVectorLength)
                {
                    Logger.LogError(ErrorType.NonEqualsInputLengths,
                        String.Format(CultureInfo.InvariantCulture, "Expected by network input-vector length: {0}\nInputed data-vector length: {1}",
                                      NetworkStructure.InputVectorLength, inputSet?.Length.ToString(CultureInfo.InvariantCulture) ?? "null"));
                    return false;
                }
            }

            return true;
        }

        /// <summary>
        /// One generation: every chromosome gives a child, the best of the parents and the children and the "luckers" survive.
        /// Returns the error of the best chromosome of the generation
        /// </summary>
        private double DoGeneration()
        {
            int populationSize = Settings.PopulationSize;

            // Parents and children (before, children were made by crossover only, and 1% of the chromosomes mutated):
            // The pool shares the chromosomes with the population (they are not changed, the children are new lists):
            List<List<double>> pool = new List<List<double>>(_population);
            pool.AddRange(CreateChildren(_population));

            double[] fitnessValues = CalculateFitnessFunctionValues(pool);

            // Indexes sorted by the error; the sorting is stable, so the order does not depend on the threads:
            int[] order = Enumerable.Range(0, pool.Count).OrderBy(i => fitnessValues[i]).ToArray();

            if (fitnessValues[order[0]] < _bestFitness)
            {
                _bestFitness = fitnessValues[order[0]];
                _bestChromosome = pool[order[0]].ToList();
            }

            _population = DoSelection(pool, order, populationSize);

            return fitnessValues[order[0]];
        }

        /// <summary>
        /// Generate whole population with copies of the network and random chromosomes
        /// </summary>
        /// <param name="network">Weights and biases of the network (before, only weights, and a broken file gave an empty chromosome)</param>
        private List<List<double>> GenerateExistentPopulation(List<double> network)
        {
            List<List<double>> generation = new List<List<double>>();

            for (int i = 0; i < Settings.PopulationSize - Settings.RandomChromosomesCount; i++)
            {
                generation.Add(network.ToList());
            }

            // Added random chromosomes:
            for (int i = 0; i < Settings.RandomChromosomesCount; i++)
            {
                generation.Add(Chromosome.GenerateRandom(NetworkStructure, _random));
            }

            return generation;
        }

        /// <summary>
        /// Errors of the chromosomes (by the index of the chromosome). The networks are evaluated one by one:
        /// before, Parallel.For with a lock around the whole body did the same, only slower
        /// </summary>
        private double[] CalculateFitnessFunctionValues(List<List<double>> generation)
        {
            double[] fitnessValues = new double[generation.Count];

            for (int i = 0; i < generation.Count; i++)
            {
                // The networks compute the same function as BProp and RProp networks: the same biases, activation function and Alpha
                NeuralNetworkGeneticAlg network = NeuralNetworkGeneticAlg.FromChromosome(generation[i], NetworkStructure);

                // The lengths of the input vectors are checked by CanTrain (before, FitnessFunction checked them for every chromosome):
                fitnessValues[i] = FitnessEvaluator.CalculateError(network, InputDatasets, OutputDatasets);
            }

            return fitnessValues;
        }

        /// <summary>
        /// A child of every chromosome: a crossover with a random partner (CrossoverChance) or a copy, then a mutation
        /// </summary>
        private List<List<double>> CreateChildren(List<List<double>> generation)
        {
            List<List<double>> children = new List<List<double>>(generation.Count);

            for (int i = 0; i < generation.Count; i++)
            {
                List<double> child;

                // A population of one chromosome has no partners (before, the search for a partner never ended):
                if (generation.Count > 1 && _random.NextDouble() < Settings.CrossoverChance)
                {
                    // A random partner other than the chromosome itself:
                    int partnerIndex = _random.Next(generation.Count - 1);

                    if (partnerIndex >= i)
                    {
                        partnerIndex++;
                    }

                    child = CrossoverOperator(generation[i], generation[partnerIndex]);
                }
                else
                {
                    child = generation[i].ToList();
                }

                MutationOperator(child);

                children.Add(child);
            }

            return children;
        }

        /// <summary>
        /// Uniform crossover: every gene from one of the parents
        /// </summary>
        private List<double> CrossoverOperator(List<double> chromosome0, List<double> chromosome1)
        {
            List<double> newChromosome = new List<double>(chromosome0.Count);

            for (int i = 0; i < chromosome0.Count; i++)
            {
                newChromosome.Add(_random.NextDouble() < 0.5 ? chromosome0[i] : chromosome1[i]);
            }

            return newChromosome;
        }

        /// <summary>
        /// Mutation: every gene changes with GeneMutationChance by Gaussian noise with MutationStandardDeviation
        /// (before, uniform noise in [-10, 10) was added to every gene of 1% of the chromosomes)
        /// </summary>
        private void MutationOperator(List<double> chromosome)
        {
            for (int i = 0; i < chromosome.Count; i++)
            {
                if (_random.NextDouble() < Settings.GeneMutationChance)
                {
                    chromosome[i] += NextGaussian() * Settings.MutationStandardDeviation;
                }
            }
        }

        /// <summary>
        /// Standard normal random value (Box–Muller transform)
        /// </summary>
        private double NextGaussian()
        {
            double u1 = 1.0 - _random.NextDouble();
            double u2 = _random.NextDouble();

            return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
        }

        /// <summary>
        /// Selection: the best populationSize − LuckersCount chromosomes and LuckersCount random different ones of the rest
        /// (before, "luckers" were taken from the index that was among the best already, and could repeat)
        /// </summary>
        /// <param name="pool">Parents and children</param>
        /// <param name="order">Indexes of the pool sorted by the error</param>
        /// <param name="populationSize"></param>
        private List<List<double>> DoSelection(List<List<double>> pool, int[] order, int populationSize)
        {
            int bestCount = populationSize - Settings.LuckersCount;

            List<List<double>> newGeneration = new List<List<double>>(populationSize);

            for (int i = 0; i < bestCount; i++)
            {
                newGeneration.Add(pool[order[i]]);
            }

            // Random different "luckers" of the rest: a partial Fisher–Yates shuffle of the rest of the order
            int[] rest = order.Skip(bestCount).ToArray();
            int luckersCount = Math.Min(Settings.LuckersCount, rest.Length);

            for (int i = 0; i < luckersCount; i++)
            {
                int k = i + _random.Next(rest.Length - i);

                int temp = rest[i];
                rest[i] = rest[k];
                rest[k] = temp;

                newGeneration.Add(pool[rest[i]]);
            }

            return newGeneration;
        }

        /// <summary>
        /// Check for degenerated population: most of the last errors are the same
        /// </summary>
        /// <param name="fitnessValuesTrace"></param>
        /// <param name="valueRoundCount"></param>
        /// <param name="overwhelmingMajorityPercent"></param>
        /// <returns></returns>
        private bool IsPopulationDegenerated(List<double> fitnessValuesTrace, int valueRoundCount = 6, double overwhelmingMajorityPercent = 0.7)
        {
            return fitnessValuesTrace.GroupBy(x => Math.Round(x, valueRoundCount)).Any(g => g.Count() > fitnessValuesTrace.Count * overwhelmingMajorityPercent);
        }

        /// <summary>
        /// Cataclysm: random chromosomes replace the part of the population chosen at random, except the best one (index 0).
        /// Before, the best one could be replaced too. Returns the number of the replaced chromosomes
        /// </summary>
        private int DoCataclysm(List<List<double>> generation, double removingPercent)
        {
            int replacedCount = Math.Min((int)(generation.Count * removingPercent), generation.Count - 1);

            // Indexes 1..Count-1 in random order (Fisher–Yates; before, the shuffle gave unequal chances to the permutations):
            int[] candidates = Enumerable.Range(1, generation.Count - 1).ToArray();

            for (int i = candidates.Length - 1; i > 0; i--)
            {
                int k = _random.Next(i + 1);

                int temp = candidates[i];
                candidates[i] = candidates[k];
                candidates[k] = temp;
            }

            for (int i = 0; i < replacedCount; i++)
            {
                generation[candidates[i]] = Chromosome.GenerateRandom(NetworkStructure, _random);
            }

            return replacedCount;
        }
    }
}
