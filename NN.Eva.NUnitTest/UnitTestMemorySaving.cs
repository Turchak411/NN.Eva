using System;
using System.IO;
using System.Linq;
using NN.Eva.Core;
using NN.Eva.Core.ResilientPropagation;
using NN.Eva.Core.ResilientPropagation.ActivationFunctions;
using NN.Eva.Models;
using NN.Eva.Services;
using NUnit.Framework;
using NUnit.Framework.Legacy;

namespace NN.Eva.NUnitTest
{
    /// <summary>
    /// Saving memory files: one writer for the whole file (6.7), atomic replacement with a backup (7.2)
    /// </summary>
    public class UnitTestMemorySaving
    {
        private static readonly NetworkStructure Structure = new NetworkStructure { InputVectorLength = 3, NeuronsByLayers = new[] { 4, 2 } };

        private string _folder;

        private string _path;

        [SetUp]
        public void Setup()
        {
            _folder = Path.Combine(TestContext.CurrentContext.WorkDirectory, "MemorySavingTest");

            if (Directory.Exists(_folder))
            {
                Directory.Delete(_folder, true);
            }

            Directory.CreateDirectory(_folder);
            _path = Path.Combine(_folder, "memory.txt");
        }

        private static NetworkMemory CreateMemory(int seed)
        {
            var rnd = new Random(seed);
            var memory = new NetworkMemory("test", Structure);

            for (int layer = 0; layer < Structure.NeuronsByLayers.Length; layer++)
            {
                int inputsCount = layer == 0 ? Structure.InputVectorLength : Structure.NeuronsByLayers[layer - 1];

                for (int neuron = 0; neuron < Structure.NeuronsByLayers[layer]; neuron++)
                {
                    double[] weights = Enumerable.Range(0, inputsCount).Select(_ => rnd.NextDouble() - 0.5).ToArray();
                    memory.Add(layer, neuron, new NeuronMemory(1, rnd.NextDouble() - 0.5, weights));
                }
            }

            return memory;
        }

        private string[] FilesInFolder()
        {
            return Directory.GetFiles(_folder).Select(path => Path.GetFileName(path)).OrderBy(name => name).ToArray();
        }

        [Test]
        public void SaveMemory_Overwrite_PreviousVersionKeptAsBackup()
        {
            new NeuralNetwork(CreateMemory(1), Structure).SaveMemory(_path, Structure);
            string first = File.ReadAllText(_path);

            CollectionAssert.AreEqual(new[] { "memory.txt" }, FilesInFolder(), "No backup of a new file, no temporary file");

            new NeuralNetwork(CreateMemory(2), Structure).SaveMemory(_path, Structure);

            CollectionAssert.AreEqual(new[] { "memory.txt", "memory.txt.bak" }, FilesInFolder());
            ClassicAssert.AreEqual(first, File.ReadAllText(_path + ".bak"));
            ClassicAssert.AreNotEqual(first, File.ReadAllText(_path));

            // The saved file is read back as the saved network:
            NetworkMemory saved = FileManager.ReadMemoryFile(_path);
            ClassicAssert.AreEqual(CreateMemory(2).GetNeuron(1, 1).Weights, saved.GetNeuron(1, 1).Weights);
        }

        [Test]
        public void Exception_WhileWriting_PreviousFileWhole()
        {
            new NeuralNetwork(CreateMemory(1), Structure).SaveMemory(_path, Structure);
            string previous = File.ReadAllText(_path);

            // Before, the file was deleted first and written neuron by neuron: an exception left a cut file
            Assert.Throws<InvalidOperationException>(() => FileManager.WriteMemoryFile(_path, fileWriter =>
            {
                FileManager.WriteNetworkMetadata(fileWriter, Structure.InputVectorLength, Structure.NeuronsByLayers);
                throw new InvalidOperationException("Stop in the middle");
            }));

            ClassicAssert.AreEqual(previous, File.ReadAllText(_path));
            CollectionAssert.AreEqual(new[] { "memory.txt" }, FilesInFolder(), "The temporary file is deleted");

            // An error of the network's own saving (a structure of another network) does not touch the file either:
            var otherStructure = new NetworkStructure { InputVectorLength = Structure.InputVectorLength, NeuronsByLayers = new[] { 1 } };
            Assert.Throws<ArgumentException>(() => new NeuralNetwork(CreateMemory(2), Structure).SaveMemory(_path, otherStructure));
            ClassicAssert.AreEqual(previous, File.ReadAllText(_path));
        }

        [Test]
        public void RProp_SavesSameFileAsBProp()
        {
            NetworkMemory memory = CreateMemory(3);
            string rpropPath = Path.Combine(_folder, "rprop.txt");

            new NeuralNetwork(memory, Structure).SaveMemory(_path, Structure);
            new NeuralNetworkRProp(ActivationFunctionFactory.Create(Structure), Structure, memory).SaveMemory(rpropPath, Structure);

            ClassicAssert.AreEqual(File.ReadAllText(_path), File.ReadAllText(rpropPath));
        }

        [Test]
        public void ObsoleteNeuronByNeuronSaving_SameFile()
        {
            NetworkMemory memory = CreateMemory(4);
            var network = new NeuralNetwork(memory, Structure);
            var rprop = new NeuralNetworkRProp(ActivationFunctionFactory.Create(Structure), Structure, memory);

            network.SaveMemory(_path, Structure);

            string oldWayPath = Path.Combine(_folder, "old_way.txt");
            string oldWayRPropPath = Path.Combine(_folder, "old_way_rprop.txt");

#pragma warning disable CS0618 // the public neuron-by-neuron methods still work as before, will be removed in 2.0
            FileManager.PrepareToSaveMemory(oldWayPath, Structure);
            FileManager.PrepareToSaveMemory(oldWayRPropPath, Structure);

            var layers = (Layer[])typeof(NeuralNetwork).GetField("_layerList", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!
                                                       .GetValue(network)!;

            for (int i = 0; i < layers.Length; i++)
            {
                layers[i].SaveMemory(i, oldWayPath);
            }

            var rpropLayers = (Core.ResilientPropagation.Layers.LayerRProp[])typeof(NeuralNetworkRProp)
                .GetField("Layers", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!.GetValue(rprop)!;

            for (int i = 0; i < rpropLayers.Length; i++)
            {
                rpropLayers[i].SaveMemory(i, oldWayRPropPath);
            }
#pragma warning restore CS0618

            ClassicAssert.AreEqual(File.ReadAllText(_path), File.ReadAllText(oldWayPath));
            ClassicAssert.AreEqual(File.ReadAllText(_path), File.ReadAllText(oldWayRPropPath));
        }

        [Test]
        public void NetworkMemoryCreatedFromClearMemory_WithoutTemporaryFile()
        {
            var location = new MemoryLocation(_folder);
            ClassicAssert.IsTrue(FileManager.PrepareMemory(location, Structure));
            File.Delete(location.NetworkMemoryFilePath);

            string memoryPath = FileManager.CreateNetworkMemoryIfMissing(location, MemoryLocation.NetworkMemoryFileName);

            ClassicAssert.AreEqual(File.ReadAllText(location.ClearMemoryFilePath), File.ReadAllText(memoryPath));
            ClassicAssert.IsFalse(File.Exists(memoryPath + ".tmp"));
        }
    }
}
