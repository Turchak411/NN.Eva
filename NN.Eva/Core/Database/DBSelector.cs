using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using MySql.Data.MySqlClient;
using NN.Eva.Models;
using NN.Eva.Models.Database;
using NN.Eva.Services;
using NN.Eva.Services.Database;

namespace NN.Eva.Core.Database
{
    public class DBSelector
    {
        // Column positions follow the VALUES order of the INSERT queries in DBInserter:
        //   layers:  id, userId, networkId, number
        //   neurons: id, userId, layerId, number, offsetValue, offsetWeight
        //   weights: id, userId, neuronId, number, value
        // Rows are sorted by the "number" column on the client side.
        private const int IdColumn = 0;
        private const int NumberColumn = 3;
        private const int OffsetValueColumn = 4;
        private const int OffsetWeightColumn = 5;
        private const int WeightValueColumn = 4;

        internal const string LayersByNetworkQuery = "SELECT * FROM layers WHERE networkId = @id";
        internal const string NeuronsByLayerQuery = "SELECT * FROM neurons WHERE layerId = @id";
        private const string WeightsByNeuronQuery = "SELECT * FROM weights WHERE neuronId = @id";

        /// <summary>
        /// Database configuarion
        /// </summary>
        public DatabaseConfig DatabaseConfiguration { get; set; }

        public DBSelector(DatabaseConfig databaseConfiguration)
        {
            DatabaseConfiguration = databaseConfiguration;
        }

        /// <summary>
        /// Getting ids of network's layers ordered by layer number
        /// </summary>
        public List<Guid> GetLayerIDList(Guid networkID)
        {
            using (MySqlConnection connection = OpenConnection(DatabaseConfiguration))
            {
                return SelectIDs(connection, null, LayersByNetworkQuery, networkID);
            }
        }

        /// <summary>
        /// Getting ids of layer's neurons ordered by neuron number
        /// </summary>
        public List<Guid> GetNeuronsIDList(Guid layerID)
        {
            using (MySqlConnection connection = OpenConnection(DatabaseConfiguration))
            {
                return SelectIDs(connection, null, NeuronsByLayerQuery, layerID);
            }
        }

        /// <summary>
        /// Getting neuron's weights ordered by weight number
        /// </summary>
        public List<double> GetWeightsList(Guid neuronID)
        {
            using (MySqlConnection connection = OpenConnection(DatabaseConfiguration))
            {
                return SelectWeights(connection, neuronID);
            }
        }

        /// <summary>
        /// Loading network's memory from database and saving it to memory-file
        /// in the same format as the network itself saves it
        /// </summary>
        /// <param name="networkID">Id of the network in table "networks"</param>
        /// <param name="destinationMemoryFilePath">Memory-file to create or overwrite</param>
        /// <returns>Structure of the loaded network</returns>
        /// <exception cref="InvalidDataException">The network is missing or its data is inconsistent</exception>
        public NetworkStructure LoadMemoryToFile(Guid networkID, string destinationMemoryFilePath)
        {
            var layers = new List<List<NeuronRecord>>();

            using (MySqlConnection connection = OpenConnection(DatabaseConfiguration))
            {
                List<Guid> layerIDs = SelectIDs(connection, null, LayersByNetworkQuery, networkID);

                if (layerIDs.Count == 0)
                {
                    throw new InvalidDataException($"Network {networkID} is not found in the database.");
                }

                foreach (Guid layerID in layerIDs)
                {
                    List<NeuronRecord> neurons = SelectOrdered(connection, null, NeuronsByLayerQuery, layerID,
                        record => new NeuronRecord
                        {
                            Id = ParseGuid(record[IdColumn]),
                            OffsetValue = ParseDouble(record[OffsetValueColumn]),
                            OffsetWeight = ParseDouble(record[OffsetWeightColumn])
                        });

                    if (neurons.Count == 0)
                    {
                        throw new InvalidDataException($"Layer {layerID} of network {networkID} has no neurons in the database.");
                    }

                    foreach (NeuronRecord neuron in neurons)
                    {
                        neuron.Weights = SelectWeights(connection, neuron.Id).ToArray();
                    }

                    layers.Add(neurons);
                }
            }

            var networkStructure = new NetworkStructure
            {
                InputVectorLength = layers[0][0].Weights.Length,
                NeuronsByLayers = layers.Select(layer => layer.Count).ToArray()
            };

            // Validating before writing, so a broken record does not overwrite an existing memory-file:
            for (int i = 0; i < layers.Count; i++)
            {
                int expectedWeightsCount = i == 0 ? networkStructure.InputVectorLength : networkStructure.NeuronsByLayers[i - 1];

                for (int k = 0; k < layers[i].Count; k++)
                {
                    if (layers[i][k].Weights.Length != expectedWeightsCount || expectedWeightsCount == 0)
                    {
                        throw new InvalidDataException(
                            $"Network {networkID}: neuron {k} of layer {i} has {layers[i][k].Weights.Length} weights, expected {expectedWeightsCount}.");
                    }
                }
            }

            // Saving through the same methods as NeuralNetwork.SaveMemory, so the file format is identical,
            // and atomically: the existing memory file is replaced only by a whole new one
            FileManager.WriteMemoryFile(destinationMemoryFilePath, fileWriter =>
            {
                FileManager.WriteNetworkMetadata(fileWriter, networkStructure.InputVectorLength, networkStructure.NeuronsByLayers);

                for (int i = 0; i < layers.Count; i++)
                {
                    for (int k = 0; k < layers[i].Count; k++)
                    {
                        NeuronRecord neuron = layers[i][k];
                        FileManager.WriteNeuron(fileWriter, i, k, neuron.Weights, neuron.OffsetValue, neuron.OffsetWeight);
                    }
                }
            });

            return networkStructure;
        }

        #region Query helpers

        internal static MySqlConnection OpenConnection(DatabaseConfig databaseConfiguration)
        {
            var connection = new MySqlConnection(new DatabaseConfigurator().ReturnDatabaseConnection(databaseConfiguration));

            try
            {
                connection.Open();
            }
            catch (Exception ex)
            {
                connection.Dispose();
                Logger.LogError(ErrorType.DBConnectionError, ex);
                throw;
            }

            return connection;
        }

        /// <summary>
        /// Selecting ids of rows filtered by a parent id and ordered by the "number" column
        /// </summary>
        internal static List<Guid> SelectIDs(MySqlConnection connection, MySqlTransaction transaction, string query, Guid parentID)
        {
            return SelectOrdered(connection, transaction, query, parentID, record => ParseGuid(record[IdColumn]));
        }

        private static List<double> SelectWeights(MySqlConnection connection, Guid neuronID)
        {
            return SelectOrdered(connection, null, WeightsByNeuronQuery, neuronID, record => ParseDouble(record[WeightValueColumn]));
        }

        private static List<T> SelectOrdered<T>(MySqlConnection connection, MySqlTransaction transaction, string query, Guid parentID,
                                                Func<MySqlDataReader, T> map)
        {
            var rows = new List<KeyValuePair<int, T>>();

            using (var command = new MySqlCommand(query, connection, transaction))
            {
                command.Parameters.AddWithValue("@id", parentID.ToString());

                using (MySqlDataReader reader = command.ExecuteReader())
                {
                    while (reader.Read())
                    {
                        int number = Convert.ToInt32(reader[NumberColumn], CultureInfo.InvariantCulture);
                        rows.Add(new KeyValuePair<int, T>(number, map(reader)));
                    }
                }
            }

            return rows.OrderBy(row => row.Key).Select(row => row.Value).ToList();
        }

        private static Guid ParseGuid(object value)
        {
            return value is Guid guid ? guid : Guid.Parse(Convert.ToString(value, CultureInfo.InvariantCulture));
        }

        private static double ParseDouble(object value)
        {
            // Numbers were always written with '.' as decimal separator (as text or as DOUBLE columns):
            return Convert.ToDouble(value, CultureInfo.InvariantCulture);
        }

        private class NeuronRecord
        {
            public Guid Id;
            public double OffsetValue;
            public double OffsetWeight;
            public double[] Weights;
        }

        #endregion
    }
}
