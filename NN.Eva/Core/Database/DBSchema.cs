using System;
using System.Linq;
using MySql.Data.MySqlClient;
using NN.Eva.Models;
using NN.Eva.Models.Database;
using NN.Eva.Services;
using NN.Eva.Services.Database;

namespace NN.Eva.Core.Database
{
    /// <summary>
    /// Table of the database: its name and the columns the library writes and reads.
    /// The schema (DDL) is docs/database/schema.sql; every query names its columns,
    /// so a column added to a table or a different order of columns does not break it
    /// (before, INSERT ... VALUES(...) had no list of columns, and SELECT * was read by column positions)
    /// </summary>
    internal sealed class DBTable
    {
        public DBTable(string name, params string[] columns)
        {
            Name = name;
            Columns = columns;
        }

        public string Name { get; }

        /// <summary>
        /// Columns in the order of the values of an inserted row
        /// </summary>
        public string[] Columns { get; }

        /// <summary>
        /// "`id`, `userId`, ..." for INSERT
        /// </summary>
        public string ColumnList => string.Join(", ", Columns.Select(Quote));

        /// <summary>
        /// Quoting a name of a table or a column. Names are constants of DBSchema, never user input
        /// </summary>
        public static string Quote(string name)
        {
            return "`" + name + "`";
        }
    }

    /// <summary>
    /// Tables of the network's memory, as in docs/database/schema.sql
    /// </summary>
    internal static class DBSchema
    {
        public const string IdColumn = "id";
        public const string UserIdColumn = "userId";
        public const string NumberColumn = "number";

        /// <summary>
        /// The date of saving, UTC (before, local time)
        /// </summary>
        public const string SavingDateColumn = "savingDate";

        public const string NetworkIdColumn = "networkId";
        public const string LayerIdColumn = "layerId";
        public const string NeuronIdColumn = "neuronId";
        public const string OffsetValueColumn = "offsetValue";
        public const string OffsetWeightColumn = "offsetWeight";
        public const string ValueColumn = "value";

        public static readonly DBTable Networks = new DBTable("networks", IdColumn, UserIdColumn, SavingDateColumn, "networkStructure", "iterations");

        public static readonly DBTable Layers = new DBTable("layers", IdColumn, UserIdColumn, NetworkIdColumn, NumberColumn);

        public static readonly DBTable Neurons = new DBTable("neurons", IdColumn, UserIdColumn, LayerIdColumn, NumberColumn, OffsetValueColumn, OffsetWeightColumn);

        public static readonly DBTable Weights = new DBTable("weights", IdColumn, UserIdColumn, NeuronIdColumn, NumberColumn, ValueColumn);

        public static readonly DBTable[] Tables = { Networks, Layers, Neurons, Weights };

        /// <summary>
        /// "SELECT `c0`, `c1` FROM `table` WHERE `parentColumn` = @id ORDER BY `number`"
        /// </summary>
        public static string SelectByParentQuery(DBTable table, string parentColumn, params string[] columns)
        {
            return "SELECT " + string.Join(", ", columns.Select(DBTable.Quote)) +
                   " FROM " + DBTable.Quote(table.Name) +
                   " WHERE " + DBTable.Quote(parentColumn) + " = @id" +
                   " ORDER BY " + DBTable.Quote(NumberColumn);
        }

        /// <summary>
        /// "INSERT INTO `table` (`c0`, `c1`, ...) VALUES "
        /// </summary>
        public static string InsertQueryStart(DBTable table)
        {
            return "INSERT INTO " + DBTable.Quote(table.Name) + " (" + table.ColumnList + ") VALUES ";
        }

        /// <summary>
        /// "DELETE FROM `table` WHERE `column` = @id"
        /// </summary>
        public static string DeleteQuery(DBTable table, string column)
        {
            return "DELETE FROM " + DBTable.Quote(table.Name) + " WHERE " + DBTable.Quote(column) + " = @id";
        }

        /// <summary>
        /// The date of saving: UTC to the second (before, local time)
        /// </summary>
        public static DateTime GetSavingDate()
        {
            DateTime now = DateTime.UtcNow;
            return new DateTime(now.Year, now.Month, now.Day, now.Hour, now.Minute, now.Second, DateTimeKind.Utc);
        }

        /// <summary>
        /// Opening a new connection: the only place where connections are created
        /// (before, there were three copies, and a failed creation returned null, so NullReferenceException followed)
        /// </summary>
        /// <exception cref="MySqlException">The database is not available (the error is logged)</exception>
        /// <exception cref="ArgumentNullException">databaseConfiguration is null</exception>
        public static MySqlConnection OpenConnection(DatabaseConfig databaseConfiguration)
        {
            if (databaseConfiguration == null)
            {
                throw new ArgumentNullException(nameof(databaseConfiguration));
            }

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
    }
}
