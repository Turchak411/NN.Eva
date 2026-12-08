using System;
using System.Collections.Generic;

namespace NN.Eva.Extensions
{
    /// <summary>
    /// Helpers of the genetic algorithm of previous versions. The library no longer uses them
    /// </summary>
    [Obsolete("Helpers of the genetic algorithm that got into IntelliSense of every List<double>; the library no longer uses them. Use new List<T>(list) or LINQ. Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
    public static class CollectionExtension
    {
        /// <summary>
        /// Cloning generation in genetic algorithm: a new list of copies of the chromosomes.
        /// Before, the copy was shallow (the chromosomes were shared), though the method was called "Clone"
        /// </summary>
        /// <param name="generation"></param>
        /// <returns></returns>
        public static List<List<double>> CloneGeneration(this List<List<double>> generation)
        {
            List<List<double>> newGeneration = new List<List<double>>(generation.Count);

            for (int i = 0; i < generation.Count; i++)
            {
                newGeneration.Add(new List<double>(generation[i]));
            }

            return newGeneration;
        }

        /// <summary>
        /// Cloning chromosome in genetic algorithm
        /// </summary>
        /// <param name="chromosome"></param>
        /// <returns></returns>
        public static List<double> CloneChromosome(this List<double> chromosome)
        {
            return new List<double>(chromosome);
        }

        /// <summary>
        /// Swapping items in list in genetic algorithm
        /// </summary>
        /// <param name="list"></param>
        /// <param name="index0"></param>
        /// <param name="index1"></param>
        public static void SwapItems(this List<List<double>> list, int index0, int index1)
        {
            List<double> tempItem = list[index0];
            list[index0] = list[index1];
            list[index1] = tempItem;
        }
    }
}
