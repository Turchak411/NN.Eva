using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using MySql.Data.MySqlClient;
using NN.Eva.Models;
using NN.Eva.Models.Database;
using NN.Eva.Services;

namespace NN.Eva.Core.Database
{
    // Hidden from IntelliSense: the machinery of the library, it will be internal in 2.0 (see docs/MIGRATION.md)
    [System.ComponentModel.EditorBrowsable(System.ComponentModel.EditorBrowsableState.Never)]
    public class DBSelector
    {
        // Columns are selected and read by name, rows are ordered by "number" (see DBSchema).
        // Before, SELECT * was read by column positions, so any change of a table broke loading:
        internal static readonly string LayersByNetworkQuery =
            DBSchema.SelectByParentQuery(DBSchema.Layers, DBSchema.NetworkIdColumn, DBSchema.IdColumn);

        internal static readonly string NeuronsByLayerQuery =
            DBSchema.SelectByParentQuery(DBSchema.Neurons, DBSchema.LayerIdColumn, DBSchema.IdColumn, DBSchema.OffsetValueColumn, DBSchema.OffsetWeightColumn);

        internal static readonly string WeightsByNeuronQuery =
            DBSchema.SelectByParentQuery(DBSchema.Weights, DBSchema.NeuronIdColumn, DBSchema.ValueColumn);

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
            using (MySqlConnection connection = DBSchema.OpenConnection(DatabaseConfiguration))
            {
                return SelectIDs(connection, null, LayersByNetworkQuery, networkID);
            }
        }

        /// <summary>
        /// Getting ids of layer's neurons ordered by neuron number
        /// </summary>
        public List<Guid> GetNeuronsIDList(Guid layerID)
        {
            using (MySqlConnection connection = DBSchema.OpenConnection(DatabaseConfiguration))
            {
                return SelectIDs(connection, null, NeuronsByLayerQuery, layerID);
            }
        }

        /// <summary>
        /// Getting neuron's weights ordered by weight number
        /// </summary>
        public List<double> GetWeightsList(Guid neuronID)
        {
            using (MySqlConnection connection = DBSchema.OpenConnection(DatabaseConfiguration))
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
            var layers = new List<List<NeuronDBRecord>>();

            using (MySqlConnection connection = DBSchema.OpenConnection(DatabaseConfiguration))
            {
                List<Guid> layerIDs = SelectIDs(connection, null, LayersByNetworkQuery, networkID);

                if (layerIDs.Count == 0)
                {
                    throw new InvalidDataException($"Network {networkID} is not found in the database.");
                }

                foreach (Guid layerID in layerIDs)
                {
                    List<NeuronDBRecord> neurons = SelectOrdered(connection, null, NeuronsByLayerQuery, layerID,
                        record => new NeuronDBRecord
                        {
                            Id = ParseGuid(record[DBSchema.IdColumn]),
                            OffsetValue = ParseDouble(record[DBSchema.OffsetValueColumn]),
                            OffsetWeight = ParseDouble(record[DBSchema.OffsetWeightColumn])
                        });

                    if (neurons.Count == 0)
                    {
                        throw new InvalidDataException($"Layer {layerID} of network {networkID} has no neurons in the database.");
                    }

                    foreach (NeuronDBRecord neuron in neurons)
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
                        NeuronDBRecord neuron = layers[i][k];
                        FileManager.WriteNeuron(fileWriter, i, k, neuron.Weights, neuron.OffsetValue, neuron.OffsetWeight);
                    }
                }
            });

            return networkStructure;
        }

        #region Query helpers

        /// <summary>
        /// Selecting ids of rows filtered by a parent id and ordered by the "number" column
        /// </summary>
        internal static List<Guid> SelectIDs(MySqlConnection connection, MySqlTransaction transaction, string query, Guid parentID)
        {
            return SelectOrdered(connection, transaction, query, parentID, record => ParseGuid(record[DBSchema.IdColumn]));
        }

        private static List<double> SelectWeights(MySqlConnection connection, Guid neuronID)
        {
            return SelectOrdered(connection, null, WeightsByNeuronQuery, neuronID, record => ParseDouble(record[DBSchema.ValueColumn]));
        }

        /// <summary>
        /// Rows of the query in its order ("ORDER BY `number`"), every row mapped by the names of its columns
        /// </summary>
        private static List<T> SelectOrdered<T>(MySqlConnection connection, MySqlTransaction transaction, string query, Guid parentID,
                                                Func<MySqlDataReader, T> map)
        {
            var rows = new List<T>();

            using (var command = new MySqlCommand(query, connection, transaction))
            {
                command.Parameters.AddWithValue("@id", parentID.ToString());

                using (MySqlDataReader reader = command.ExecuteReader())
                {
                    while (reader.Read())
                    {
                        rows.Add(map(reader));
                    }
                }
            }

            return rows;
        }

        private static Guid ParseGuid(object value)
        {
            return value is Guid guid ? guid : Guid.Parse(Convert.ToString(value, CultureInfo.InvariantCulture) ?? string.Empty);
        }

        private static double ParseDouble(object value)
        {
            // Numbers were always written with '.' as decimal separator (as text or as DOUBLE columns):
            return Convert.ToDouble(value, CultureInfo.InvariantCulture);
        }

        #endregion
    }
}
