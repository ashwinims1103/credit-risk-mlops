# Home Credit Dataset Understanding

## application_train.csv
Main customer application table.
Contains target column.

Primary Key:
SK_ID_CURR

Target:
TARGET

## bureau.csv
Customer credit history from external credit bureau.

Primary Key:
SK_ID_BUREAU

Foreign Key:
SK_ID_CURR

## bureau_balance.csv
Monthly balance history for bureau loans.

Primary Key:
SK_ID_BUREAU

## previous_application.csv
Previous loan applications made by customer.

Foreign Key:
SK_ID_CURR

## credit_card_balance.csv
Credit card usage history.

Foreign Key:
SK_ID_CURR

## installments_payments.csv
Installment payment history.

Foreign Key:
SK_ID_CURR

## POS_CASH_balance.csv
POS and cash loan information.

Foreign Key:
SK_ID_CURR